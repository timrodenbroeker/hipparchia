//! Custom vertex + fragment WGSL shaders ([`RenderShader`]) drawn with
//! points, lines, or triangles (and instanced variants) in canvas-pixel
//! coordinates (origin top-left, Y growing down).

use std::ops::Range;
use std::sync::atomic::Ordering;

use crate::buffer::{
    validate_buffer_slots, Buffer, BufferBinding, BufferElementKind, BufferStageVisibility,
    ShaderBufferSlot,
};
use crate::color::HighlightColor;
use crate::context::{Context, PendingRenderStep};
use crate::shader::{
    byte_offset_to_line_col, format_validation_error, pack_uniform_buffer, skip_ws_and_comments,
    validate_source_length, validate_uniforms, BuiltinUniforms, ShaderCacheKey, ShaderError,
    ShaderKind, ShaderLimitKind, UniformValue, BUILTIN_SHADER_LIB_NAMES, NEXT_SHADER_ID,
    SHADER_LIB_WGSL,
};
use crate::texture::{validate_texture_slots, ShaderTextureSlot, TextureBinding};

/// Maximum vertices per single `draw_*` call.
pub const MAX_DRAW_VERTICES: u32 = 65_536;

/// Maximum instances per single `draw_*_instanced` call.
pub const MAX_DRAW_INSTANCES: u32 = 65_536;

/// Maximum `vertex_count * instance_count` per single draw call.
pub const MAX_DRAW_TOTAL_VERTICES: u64 = 262_144;

/// Maximum total GPU shader passes (`draw_shader` + `draw_*`) per frame.
pub const MAX_GPU_PASSES_PER_FRAME: u32 = 64;

/// Maximum total vertex invocations across all `RenderShader` draws in one frame.
pub const MAX_FRAME_VERTICES: u64 = 1_048_576;

/// Maximum fields allowed inside `struct Varyings` on a [`RenderShader`].
pub const MAX_VARYING_FIELDS: usize = 8;

/// Primitive topology for [`RenderShader`] draw calls.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrimitiveTopology {
    /// 1x1 pixel points (`wgpu::PrimitiveTopology::PointList`).
    Points = 0,
    /// Line segments (`wgpu::PrimitiveTopology::LineList`, 2 vertices per line).
    Lines = 1,
    /// Triangles (`wgpu::PrimitiveTopology::TriangleList`, 3 vertices per triangle).
    Triangles = 2,
    /// Screen-aligned squares expanded from each vertex (`TriangleList`, 6 vertices per quad).
    Quads = 3,
}

impl PrimitiveTopology {
    /// Decode from the stable wasm ABI discriminant.
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Points),
            1 => Some(Self::Lines),
            2 => Some(Self::Triangles),
            3 => Some(Self::Quads),
            _ => None,
        }
    }

    /// Convert into the corresponding `wgpu::PrimitiveTopology`.
    pub fn to_wgpu(self) -> wgpu::PrimitiveTopology {
        match self {
            Self::Points => wgpu::PrimitiveTopology::PointList,
            Self::Lines => wgpu::PrimitiveTopology::LineList,
            Self::Triangles | Self::Quads => wgpu::PrimitiveTopology::TriangleList,
        }
    }

    /// Vertex entry point name inside the wrapped `RenderShader` WGSL module.
    pub(crate) fn vertex_entry_point(self) -> &'static str {
        match self {
            Self::Quads => "_hp_vs_quad",
            Self::Points | Self::Lines | Self::Triangles => "_hp_vs_main",
        }
    }
}

/// Convert canvas pixel coordinates (origin top-left, Y growing down) to WebGPU
/// clip-space NDC (`[-1, 1]` X left-to-right, `[-1, 1]` Y bottom-to-top).
///
/// Matches the exact vertex-stage conversion used by Hipparchia's built-in
/// shape renderer and [`RenderShader`].
#[inline]
pub fn pixel_to_clip(pos: [f32; 2], resolution: [f32; 2]) -> [f32; 2] {
    [
        pos[0] / resolution[0] * 2.0 - 1.0,
        1.0 - pos[1] / resolution[1] * 2.0,
    ]
}

/// Coordinate space returned by a [`RenderShader`]'s `vertex` function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexMode {
    /// Canvas-pixel `vec2f` positions (origin top-left, Y growing down, no depth buffer).
    Pixel,
    /// Raw WebGPU clip-space `vec4f` positions (depth-tested with `LessEqual`).
    Clip,
}

/// One recorded [`RenderShader`] draw call handed to the renderer in exact draw order.
#[derive(Clone, Debug)]
pub struct RenderShaderDraw {
    pub key: ShaderCacheKey,
    pub wgsl: String,
    pub uniform_bytes: Vec<u8>,
    /// Packed `_HpRenderParams` uniform bytes (`[quad_size, highlight_mode, dither_tag, 0, r, g, b, a]`).
    pub render_params_bytes: Vec<u8>,
    /// Bound read-only storage buffers (`@group(1)`).
    pub buffers: Vec<BufferBinding>,
    /// Bound read-only user textures (`@group(1)` after buffers).
    pub textures: Vec<TextureBinding>,
    /// `true` when `vertex` returns `Vertex(vec4f, ...)` (enables depth testing).
    pub clip_space: bool,
    pub topology: PrimitiveTopology,
    pub vertex_count: u32,
    pub instance_count: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VaryingField {
    pub name: String,
    pub wgsl_type: &'static str,
    pub is_integer: bool,
    pub byte_offset: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct WrappedRenderWgsl {
    pub code: String,
    pub vertex_mode: VertexMode,
    pub user_byte_start: usize,
    pub user_byte_end: usize,
    pub postamble_vertex_call_start: usize,
    pub postamble_vertex_call_end: usize,
    pub postamble_quad_vertex_call_start: usize,
    pub postamble_quad_vertex_call_end: usize,
    pub postamble_fragment_call_start: usize,
    pub postamble_fragment_call_end: usize,
    pub has_varyings: bool,
    /// `(wrapped_range_in_HpVsOut, user_byte_offset)` for each flattened varying field.
    pub vs_out_field_spans: Vec<(Range<usize>, usize)>,
    /// Derived stage visibility for each bound buffer in declaration order.
    pub buffer_visibilities: Vec<BufferStageVisibility>,
    /// Derived stage visibility for each bound texture in declaration order.
    pub texture_visibilities: Vec<BufferStageVisibility>,
}

/// A custom WGSL vertex + fragment shader drawn with [`draw_points`](crate::draw_points),
/// [`draw_lines`](crate::draw_lines), [`draw_triangles`](crate::draw_triangles),
/// [`draw_quads`](crate::draw_quads), and their `_instanced` variants.
///
/// Write `fn vertex(index: u32, instance: u32) -> Vertex` and
/// `fn fragment(...) -> vec4f` (plus an optional `struct Varyings { ... }` and
/// any helper functions). Positions returned in `Vertex` are in canvas pixels
/// (origin top-left, Y growing down, matching `circle()` and `mouse_x()`).
///
/// Hipparchia wraps the shader with:
/// - `u`: uniform block containing `resolution`, `mouse`, `time`, `frame`,
///   `mouse_pressed`, `progress`, and every custom uniform declared with
///   [`RenderShader::uniform`].
/// - Read-only GPU storage buffers bound with [`RenderShader::buffer`], with
///   vertex/fragment stage visibility derived automatically from usage.
/// - `Vertex(pos)` (when no `struct Varyings` is declared) or
///   `Vertex(pos, Varyings(...))` (when `struct Varyings` is declared, flattened
///   automatically into inter-stage locations with `@interpolate(flat)` on integer fields).
/// - Built-in WGSL helpers for noise, looping noise, hashing, 2D SDFs, math,
///   and easing (note: `canvas(uv)` is only available in [`PixelShader`](crate::PixelShader)).
///
/// Fragment output is alpha-blended onto the canvas and converted to Hipparchia's
/// 128-level greyscale using Rec. 601 luminance (`0.299 R + 0.587 G + 0.114 B`),
/// or rendered in the sketch's locked spot color when [`RenderShader::highlight`]
/// is enabled.
#[derive(Clone, Debug)]
pub struct RenderShader {
    id: u64,
    schema_version: u64,
    source: String,
    uniforms: Vec<(String, UniformValue)>,
    buffers: Vec<ShaderBufferSlot>,
    textures: Vec<ShaderTextureSlot>,
    highlight_color: Option<HighlightColor>,
    buffer_swap_error: Option<ShaderError>,
    validation: Result<WrappedRenderWgsl, ShaderError>,
    empty: bool,
}

impl Default for RenderShader {
    /// An empty placeholder shader (useful for initializing `#[derive(Default)]`
    /// sketch fields before replacing them in `setup`). Drawing an empty default
    /// shader is a no-op.
    fn default() -> Self {
        Self {
            id: 0,
            schema_version: 0,
            source: String::new(),
            uniforms: Vec::new(),
            buffers: Vec::new(),
            textures: Vec::new(),
            highlight_color: None,
            buffer_swap_error: None,
            validation: Ok(WrappedRenderWgsl {
                code: String::new(),
                vertex_mode: VertexMode::Pixel,
                user_byte_start: 0,
                user_byte_end: 0,
                postamble_vertex_call_start: 0,
                postamble_vertex_call_end: 0,
                postamble_quad_vertex_call_start: 0,
                postamble_quad_vertex_call_end: 0,
                postamble_fragment_call_start: 0,
                postamble_fragment_call_end: 0,
                has_varyings: false,
                vs_out_field_spans: Vec::new(),
                buffer_visibilities: Vec::new(),
                texture_visibilities: Vec::new(),
            }),
            empty: true,
        }
    }
}

impl RenderShader {
    /// Create a new [`RenderShader`] from WGSL source defining
    /// `fn vertex(index: u32, instance: u32) -> Vertex` and
    /// `fn fragment(...) -> vec4f` (with an optional `struct Varyings`).
    ///
    /// Returning `Vertex(vec2f, ...)` runs in 2D canvas-pixel mode (no depth).
    /// Returning `Vertex(vec4f, ...)` is detected automatically as 3D clip-space
    /// mode with depth testing (`LessEqual`).
    ///
    /// Validates the WGSL immediately with `naga` (re-validating if custom
    /// uniforms, buffers, or textures are subsequently declared). Never panics
    /// on invalid WGSL; inspect [`RenderShader::error`] or let draw calls
    /// report the error once without crashing.
    pub fn new(source: impl Into<String>) -> Self {
        let mut shader = Self {
            id: NEXT_SHADER_ID.fetch_add(1, Ordering::Relaxed),
            schema_version: 1,
            source: source.into(),
            uniforms: Vec::new(),
            buffers: Vec::new(),
            textures: Vec::new(),
            highlight_color: None,
            buffer_swap_error: None,
            validation: Err(ShaderError {
                kind: ShaderKind::Render,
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

    /// Declare a custom uniform (numeric, matrix, or `&Texture`) with its
    /// initial value and return `self` for builder chaining.
    ///
    /// Inside WGSL, numeric/matrix uniforms are accessed as `u.<name>`, while a
    /// `&Texture` exposes `<name>: texture_2d<f32>` and `<name>_sampler: sampler`.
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
    /// If `name` was not declared with [`RenderShader::uniform`] or the value's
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

    /// Bind a GPU [`Buffer`] read-only under `<name>: array<T>` and return `self`
    /// for builder chaining.
    ///
    /// Vertex/fragment stage visibility is derived automatically from usage in
    /// `vertex`, `fragment`, and any helper functions they call. Writing to a
    /// buffer in a `RenderShader` produces a validation error.
    pub fn buffer(mut self, name: impl Into<String>, buf: &Buffer) -> Self {
        self.add_buffer(name, buf);
        self
    }

    /// Bind a GPU [`Buffer`] read-only in place and re-validate the WGSL.
    pub fn add_buffer(&mut self, name: impl Into<String>, buf: &Buffer) {
        if self.empty {
            return;
        }
        self.buffers.push(ShaderBufferSlot {
            name: name.into(),
            buffer_id: buf.id(),
            elem_kind: buf.elem_kind(),
            writable: false,
        });
        self.buffer_swap_error = None;
        self.schema_version = self.schema_version.wrapping_add(1);
        self.revalidate();
    }

    /// Swap a previously declared buffer binding to another [`Buffer`] of the
    /// same element type (e.g. ping-pong) without recompiling the pipeline.
    pub fn set_buffer(&mut self, name: &str, buf: &Buffer) {
        if self.empty {
            return;
        }
        let Some(slot) = self.buffers.iter_mut().find(|s| s.name == name) else {
            self.buffer_swap_error = Some(ShaderError {
                kind: ShaderKind::Render,
                message: format!("buffer '{name}' was not declared with .buffer()"),
                line: None,
                column: None,
                snippet: None,
            });
            return;
        };
        if slot.elem_kind != buf.elem_kind() {
            self.buffer_swap_error = Some(ShaderError {
                kind: ShaderKind::Render,
                message: format!(
                    "buffer '{name}' expects {}, cannot rebind with {}",
                    slot.elem_kind.display_name(),
                    buf.elem_kind().display_name()
                ),
                line: None,
                column: None,
                snippet: None,
            });
            return;
        }
        slot.buffer_id = buf.id();
        self.buffer_swap_error = None;
    }

    /// Render fragment output in the sketch's spot highlight color (locked once
    /// per sketch, matching [`highlight`](crate::highlight)).
    ///
    /// Covered pixels (by fragment alpha) become highlight pixels at that
    /// coverage and the fragment's RGB/grey value is ignored.
    pub fn highlight(mut self, color: HighlightColor) -> Self {
        self.add_highlight(color);
        self
    }

    /// Enable spot highlight output on this shader in place.
    pub fn add_highlight(&mut self, color: HighlightColor) {
        if self.empty {
            return;
        }
        self.highlight_color = Some(color);
    }

    /// Return the derived stage visibility (`vertex`, `fragment`, or both) for
    /// a bound buffer `name`, if valid and declared.
    pub fn buffer_visibility(&self, name: &str) -> Option<BufferStageVisibility> {
        let wrapped = self.validation.as_ref().ok()?;
        let idx = self.buffers.iter().position(|s| s.name == name)?;
        wrapped.buffer_visibilities.get(idx).copied()
    }

    /// Return the derived stage visibility (`vertex`, `fragment`, or both) for
    /// a bound texture `name`, if valid and declared.
    pub fn texture_visibility(&self, name: &str) -> Option<BufferStageVisibility> {
        let wrapped = self.validation.as_ref().ok()?;
        let idx = self.textures.iter().position(|s| s.name == name)?;
        wrapped.texture_visibilities.get(idx).copied()
    }

    /// Whether this shader was detected as 3D clip-space mode (`Vertex(vec4f, ...)`),
    /// enabling depth testing (`LessEqual`).
    pub fn is_clip_space(&self) -> bool {
        self.validation
            .as_ref()
            .is_ok_and(|w| w.vertex_mode == VertexMode::Clip)
    }

    /// Re-run validation and return `Ok(())` if valid or the [`ShaderError`].
    pub fn validate(&self) -> Result<(), ShaderError> {
        if let Some(err) = &self.buffer_swap_error {
            return Err(err.clone());
        }
        match &self.validation {
            Ok(_) => Ok(()),
            Err(e) => Err(e.clone()),
        }
    }

    /// Return the validation error, if the shader is invalid.
    pub fn error(&self) -> Option<&ShaderError> {
        self.buffer_swap_error
            .as_ref()
            .or_else(|| self.validation.as_ref().err())
    }

    /// Whether the shader passed WGSL validation.
    pub fn is_valid(&self) -> bool {
        self.buffer_swap_error.is_none() && self.validation.is_ok()
    }

    /// Whether this is an empty [`RenderShader::default`] placeholder.
    pub fn is_empty(&self) -> bool {
        self.empty
    }

    /// The user's original WGSL source text.
    pub fn source(&self) -> &str {
        &self.source
    }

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

    pub(crate) fn buffer_visibilities(&self) -> Option<&[BufferStageVisibility]> {
        self.validation
            .as_ref()
            .ok()
            .map(|w| w.buffer_visibilities.as_slice())
    }

    pub(crate) fn texture_visibilities(&self) -> Option<&[BufferStageVisibility]> {
        self.validation
            .as_ref()
            .ok()
            .map(|w| w.texture_visibilities.as_slice())
    }

    fn revalidate(&mut self) {
        self.validation =
            wrap_and_validate_render(&self.source, &self.uniforms, &self.buffers, &self.textures);
    }
}

fn render_error_at(user_source: &str, byte_offset: usize, message: String) -> ShaderError {
    let (line, col, snippet) = byte_offset_to_line_col(user_source, byte_offset);
    ShaderError {
        kind: ShaderKind::Render,
        message,
        line: Some(line),
        column: Some(col),
        snippet,
    }
}

fn classify_varying_type(raw_type: &str) -> Option<(&'static str, bool)> {
    // Strip ASCII whitespace and comments inside the type expression (e.g. `vec2< f32 >`)
    let bytes = raw_type.as_bytes();
    let mut norm = String::with_capacity(raw_type.len());
    let mut pos = 0;
    while pos < bytes.len() {
        pos = skip_ws_and_comments(bytes, pos);
        if pos >= bytes.len() {
            break;
        }
        norm.push(bytes[pos] as char);
        pos += 1;
    }

    match norm.as_str() {
        "f32" => Some(("f32", false)),
        "vec2f" | "vec2<f32>" => Some(("vec2f", false)),
        "vec3f" | "vec3<f32>" => Some(("vec3f", false)),
        "vec4f" | "vec4<f32>" => Some(("vec4f", false)),
        "i32" => Some(("i32", true)),
        "u32" => Some(("u32", true)),
        "vec2i" | "vec2<i32>" => Some(("vec2i", true)),
        "vec3i" | "vec3<i32>" => Some(("vec3i", true)),
        "vec4i" | "vec4<i32>" => Some(("vec4i", true)),
        "vec2u" | "vec2<u32>" => Some(("vec2u", true)),
        "vec3u" | "vec3<u32>" => Some(("vec3u", true)),
        "vec4u" | "vec4<u32>" => Some(("vec4u", true)),
        _ => None,
    }
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Scan `user_source` (skipping `//` and nested `/* */` comments) for:
/// - top-level `@vertex`/`@fragment`/`@compute`/`@group`/`@binding` attributes
/// - top-level `fn <name>` collisions with `BUILTIN_SHADER_LIB_NAMES` or `_hp_`
/// - top-level `struct Vertex` or `struct _hp_*` collisions
/// - top-level `struct Varyings { ... }` field extraction and validation
fn scan_render_source(user_source: &str) -> Result<Option<Vec<VaryingField>>, ShaderError> {
    let bytes = user_source.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut brace_depth = 0usize;
    let mut varyings: Option<Vec<VaryingField>> = None;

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
            b'@' if brace_depth == 0 => {
                let at_pos = i;
                let attr_start = skip_ws_and_comments(bytes, i + 1);
                if attr_start < len && is_ident_start(bytes[attr_start]) {
                    let mut attr_end = attr_start + 1;
                    while attr_end < len && is_ident_cont(bytes[attr_end]) {
                        attr_end += 1;
                    }
                    let attr = &user_source[attr_start..attr_end];
                    match attr {
                        "vertex" | "fragment" | "compute" => {
                            return Err(render_error_at(
                                user_source,
                                at_pos,
                                format!(
                                    "remove '@{attr}' — Hipparchia wraps entry points automatically"
                                ),
                            ));
                        }
                        "group" | "binding" => {
                            return Err(render_error_at(
                                user_source,
                                at_pos,
                                format!(
                                    "remove '@{attr}' — Hipparchia manages uniform and resource bindings automatically"
                                ),
                            ));
                        }
                        _ => {}
                    }
                    i = attr_end;
                } else {
                    i += 1;
                }
            }
            b if is_ident_start(b) => {
                let start = i;
                i += 1;
                while i < len && is_ident_cont(bytes[i]) {
                    i += 1;
                }
                if brace_depth != 0 {
                    continue;
                }
                let kw = &user_source[start..i];
                if kw == "fn" {
                    let name_start = skip_ws_and_comments(bytes, i);
                    if name_start < len && is_ident_start(bytes[name_start]) {
                        let mut name_end = name_start + 1;
                        while name_end < len && is_ident_cont(bytes[name_end]) {
                            name_end += 1;
                        }
                        let name = &user_source[name_start..name_end];
                        if let Some(&builtin) =
                            BUILTIN_SHADER_LIB_NAMES.iter().find(|&&b| b == name)
                        {
                            return Err(render_error_at(
                                user_source,
                                name_start,
                                format!(
                                    "function '{builtin}' collides with a built-in helper of the same name"
                                ),
                            ));
                        }
                        if name.starts_with("_hp_") {
                            return Err(render_error_at(
                                user_source,
                                name_start,
                                format!("function '{name}' uses reserved internal prefix '_hp_'"),
                            ));
                        }
                        i = name_end;
                    }
                } else if kw == "struct" {
                    let name_start = skip_ws_and_comments(bytes, i);
                    if name_start < len && is_ident_start(bytes[name_start]) {
                        let mut name_end = name_start + 1;
                        while name_end < len && is_ident_cont(bytes[name_end]) {
                            name_end += 1;
                        }
                        let name = &user_source[name_start..name_end];
                        if name == "Vertex" {
                            return Err(render_error_at(
                                user_source,
                                name_start,
                                "struct 'Vertex' is defined automatically by Hipparchia; remove this declaration"
                                    .to_string(),
                            ));
                        }
                        if name.starts_with("_hp_") {
                            return Err(render_error_at(
                                user_source,
                                name_start,
                                format!("struct '{name}' uses reserved internal prefix '_hp_'"),
                            ));
                        }
                        if name == "Varyings" {
                            if varyings.is_some() {
                                return Err(render_error_at(
                                    user_source,
                                    name_start,
                                    "duplicate declaration of 'struct Varyings'".to_string(),
                                ));
                            }
                            let brace_pos = skip_ws_and_comments(bytes, name_end);
                            if brace_pos < len && bytes[brace_pos] == b'{' {
                                match parse_varyings_body(user_source, brace_pos, name_start)? {
                                    Some((fields, after_brace)) => {
                                        varyings = Some(fields);
                                        i = after_brace;
                                        continue;
                                    }
                                    None => {
                                        // Syntax error inside `struct Varyings`: stop scanning and
                                        // let `naga` report the exact WGSL parse error in user code.
                                        return Ok(None);
                                    }
                                }
                            }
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

    Ok(varyings)
}

/// Parse fields inside `struct Varyings { ... }` starting at the `{` byte offset.
/// Returns `Ok(Some((fields, byte_after_closing_brace)))`, `Ok(None)` if malformed
/// syntax should be left for `naga` to diagnose, or `Err(ShaderError)` for semantic
/// Varyings errors (unsupported type, attributes, empty struct, or > 8 fields).
fn parse_varyings_body(
    user_source: &str,
    open_brace: usize,
    struct_name_offset: usize,
) -> Result<Option<(Vec<VaryingField>, usize)>, ShaderError> {
    let bytes = user_source.as_bytes();
    let len = bytes.len();
    let mut pos = open_brace + 1;
    let mut fields = Vec::new();

    loop {
        pos = skip_ws_and_comments(bytes, pos);
        if pos >= len {
            return Ok(None);
        }
        if bytes[pos] == b'}' {
            pos += 1;
            break;
        }
        if bytes[pos] == b'@' {
            return Err(render_error_at(
                user_source,
                pos,
                "remove attributes inside 'struct Varyings' — Hipparchia assigns '@location' and '@interpolate(flat)' automatically"
                    .to_string(),
            ));
        }
        if !is_ident_start(bytes[pos]) {
            return Ok(None);
        }
        let field_start = pos;
        pos += 1;
        while pos < len && is_ident_cont(bytes[pos]) {
            pos += 1;
        }
        let field_name = &user_source[field_start..pos];

        pos = skip_ws_and_comments(bytes, pos);
        if pos >= len || bytes[pos] != b':' {
            return Ok(None);
        }
        pos += 1;
        pos = skip_ws_and_comments(bytes, pos);
        if pos >= len || bytes[pos] == b',' || bytes[pos] == b'}' {
            return Ok(None);
        }

        let type_start = pos;
        let mut angle_depth = 0usize;
        let mut paren_depth = 0usize;
        let mut bracket_depth = 0usize;
        let mut type_end = type_start;
        while pos < len {
            let next = skip_ws_and_comments(bytes, pos);
            if next != pos {
                pos = next;
                continue;
            }
            match bytes[pos] {
                b'<' => {
                    angle_depth += 1;
                    pos += 1;
                    type_end = pos;
                }
                b'>' => {
                    if angle_depth == 0 {
                        return Ok(None);
                    }
                    angle_depth -= 1;
                    pos += 1;
                    type_end = pos;
                }
                b'(' => {
                    paren_depth += 1;
                    pos += 1;
                    type_end = pos;
                }
                b')' => {
                    paren_depth = paren_depth.saturating_sub(1);
                    pos += 1;
                    type_end = pos;
                }
                b'[' => {
                    bracket_depth += 1;
                    pos += 1;
                    type_end = pos;
                }
                b']' => {
                    bracket_depth = bracket_depth.saturating_sub(1);
                    pos += 1;
                    type_end = pos;
                }
                b',' | b'}' if angle_depth == 0 && paren_depth == 0 && bracket_depth == 0 => {
                    break;
                }
                b';' if angle_depth == 0 && paren_depth == 0 && bracket_depth == 0 => {
                    return Ok(None);
                }
                _ => {
                    pos += 1;
                    type_end = pos;
                }
            }
        }
        if angle_depth != 0 || paren_depth != 0 || bracket_depth != 0 {
            return Ok(None);
        }

        let raw_type = user_source[type_start..type_end].trim();
        let Some((wgsl_type, is_integer)) = classify_varying_type(raw_type) else {
            return Err(render_error_at(
                user_source,
                type_start,
                format!(
                    "unsupported type '{raw_type}' for Varyings field '{field_name}' (supported: f32, i32, u32, vec2f/3f/4f, vec2i/3i/4i, vec2u/3u/4u)"
                ),
            ));
        };

        if fields.len() >= MAX_VARYING_FIELDS {
            return Err(render_error_at(
                user_source,
                field_start,
                format!("struct Varyings has too many fields (maximum is {MAX_VARYING_FIELDS})"),
            ));
        }

        fields.push(VaryingField {
            name: field_name.to_string(),
            wgsl_type,
            is_integer,
            byte_offset: field_start,
        });

        pos = skip_ws_and_comments(bytes, pos);
        if pos < len && bytes[pos] == b',' {
            pos += 1;
        } else if pos < len && bytes[pos] != b'}' {
            return Ok(None);
        }
    }

    if fields.is_empty() {
        return Err(render_error_at(
            user_source,
            struct_name_offset,
            "'struct Varyings' must declare at least one field (or omit 'struct Varyings' and use Vertex(pos) with fn fragment() -> vec4f)"
                .to_string(),
        ));
    }

    Ok(Some((fields, pos)))
}

/// Build the wrapped WGSL program for a [`RenderShader`], recording exact byte
/// offsets for user-relative error mapping.
pub(crate) fn wrap_render_wgsl(
    user_source: &str,
    uniforms: &[(String, UniformValue)],
    buffers: &[ShaderBufferSlot],
    textures: &[ShaderTextureSlot],
    varyings: Option<&[VaryingField]>,
    vertex_mode: VertexMode,
) -> WrappedRenderWgsl {
    let mut code = String::with_capacity(user_source.len() + SHADER_LIB_WGSL.len() + 2048);

    // --- PREAMBLE ---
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
    code.push_str("struct _HpRenderParams {\n");
    code.push_str("    quad_size: f32,\n");
    code.push_str("    highlight_mode: f32,\n");
    code.push_str("    dither_tag: u32,\n");
    code.push_str("    _pad1: u32,\n");
    code.push_str("    highlight_rgb: vec4f,\n");
    code.push_str("};\n\n");
    code.push_str("@group(0) @binding(0) var<uniform> u: _HpUniforms;\n");
    code.push_str("@group(0) @binding(1) var<uniform> _hp_render: _HpRenderParams;\n");
    let mut next_binding = 0usize;
    for buf in buffers {
        code.push_str(&format!(
            "@group(1) @binding({next_binding}) var<storage, read> {}: array<{}>;\n",
            buf.name,
            buf.elem_kind.wgsl_type()
        ));
        next_binding += 1;
    }
    for tex in textures {
        let tb = next_binding;
        let sb = next_binding + 1;
        next_binding += 2;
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

    // --- USER SOURCE ---
    let user_byte_start = code.len();
    code.push_str(user_source);
    let user_byte_end = code.len();
    if !user_source.ends_with('\n') {
        code.push('\n');
    }
    code.push('\n');

    // --- POSTAMBLE ---
    let pos_type = match vertex_mode {
        VertexMode::Pixel => "vec2f",
        VertexMode::Clip => "vec4f",
    };
    let has_varyings = varyings.is_some();
    if has_varyings {
        code.push_str("struct Vertex {\n");
        code.push_str(&format!("    pos: {pos_type},\n"));
        code.push_str("    varyings: Varyings,\n");
        code.push_str("};\n\n");
    } else {
        code.push_str("struct Vertex {\n");
        code.push_str(&format!("    pos: {pos_type},\n"));
        code.push_str("};\n\n");
    }

    let mut vs_out_field_spans = Vec::new();
    code.push_str("struct _HpVsOut {\n");
    code.push_str("    @builtin(position) _hp_pos: vec4f,\n");
    if let Some(fields) = varyings {
        for (idx, field) in fields.iter().enumerate() {
            let line_start = code.len();
            if field.is_integer {
                code.push_str(&format!(
                    "    @location({idx}) @interpolate(flat) _hp_v{idx}: {},\n",
                    field.wgsl_type
                ));
            } else {
                code.push_str(&format!(
                    "    @location({idx}) _hp_v{idx}: {},\n",
                    field.wgsl_type
                ));
            }
            let line_end = code.len();
            vs_out_field_spans.push((line_start..line_end, field.byte_offset));
        }
    }
    code.push_str("};\n\n");

    code.push_str("struct _HpFsOut {\n");
    code.push_str("    @location(0) color: vec4f,\n");
    code.push_str("    @location(1) mask: vec4f,\n");
    code.push_str("    @location(2) dither_tag: vec4f,\n");
    code.push_str("};\n\n");

    code.push_str("@vertex\n");
    code.push_str("fn _hp_vs_main(\n");
    code.push_str("    @builtin(vertex_index) _hp_vi: u32,\n");
    code.push_str("    @builtin(instance_index) _hp_ii: u32,\n");
    code.push_str(") -> _HpVsOut {\n");
    let postamble_vertex_call_start = code.len();
    code.push_str("    let _hp_v: Vertex = vertex(_hp_vi, _hp_ii);\n");
    let postamble_vertex_call_end = code.len();
    match vertex_mode {
        VertexMode::Pixel => {
            code.push_str("    let _hp_ndc = vec2f(\n");
            code.push_str("        _hp_v.pos.x / u.resolution.x * 2.0 - 1.0,\n");
            code.push_str("        1.0 - _hp_v.pos.y / u.resolution.y * 2.0,\n");
            code.push_str("    );\n");
            code.push_str("    return _HpVsOut(\n");
            code.push_str("        vec4f(_hp_ndc, 0.0, 1.0),\n");
        }
        VertexMode::Clip => {
            code.push_str("    return _HpVsOut(\n");
            code.push_str("        _hp_v.pos,\n");
        }
    }
    if let Some(fields) = varyings {
        for field in fields {
            code.push_str("        _hp_v.varyings.");
            code.push_str(&field.name);
            code.push_str(",\n");
        }
    }
    code.push_str("    );\n");
    code.push_str("}\n\n");

    code.push_str("@vertex\n");
    code.push_str("fn _hp_vs_quad(\n");
    code.push_str("    @builtin(vertex_index) _hp_qvi: u32,\n");
    code.push_str("    @builtin(instance_index) _hp_ii: u32,\n");
    code.push_str(") -> _HpVsOut {\n");
    code.push_str("    let _hp_vi = _hp_qvi / 6u;\n");
    code.push_str("    let _hp_corner = _hp_qvi % 6u;\n");
    code.push_str("    var _hp_offsets = array<vec2f, 6>(\n");
    code.push_str("        vec2f(-0.5, -0.5), vec2f(0.5, -0.5), vec2f(0.5, 0.5),\n");
    code.push_str("        vec2f(-0.5, -0.5), vec2f(0.5, 0.5), vec2f(-0.5, 0.5),\n");
    code.push_str("    );\n");
    let postamble_quad_vertex_call_start = code.len();
    code.push_str("    let _hp_v: Vertex = vertex(_hp_vi, _hp_ii);\n");
    let postamble_quad_vertex_call_end = code.len();
    match vertex_mode {
        VertexMode::Pixel => {
            code.push_str(
                "    let _hp_qpos = _hp_v.pos + _hp_offsets[_hp_corner] * _hp_render.quad_size;\n",
            );
            code.push_str("    let _hp_ndc = vec2f(\n");
            code.push_str("        _hp_qpos.x / u.resolution.x * 2.0 - 1.0,\n");
            code.push_str("        1.0 - _hp_qpos.y / u.resolution.y * 2.0,\n");
            code.push_str("    );\n");
            code.push_str("    return _HpVsOut(\n");
            code.push_str("        vec4f(_hp_ndc, 0.0, 1.0),\n");
        }
        VertexMode::Clip => {
            code.push_str("    let _hp_off = _hp_offsets[_hp_corner];\n");
            code.push_str("    let _hp_clip_off = vec2f(\n");
            code.push_str("        _hp_off.x * _hp_render.quad_size * 2.0 / u.resolution.x,\n");
            code.push_str("        -_hp_off.y * _hp_render.quad_size * 2.0 / u.resolution.y,\n");
            code.push_str("    ) * _hp_v.pos.w;\n");
            code.push_str("    return _HpVsOut(\n");
            code.push_str(
                "        vec4f(_hp_v.pos.xy + _hp_clip_off, _hp_v.pos.z, _hp_v.pos.w),\n",
            );
        }
    }
    if let Some(fields) = varyings {
        for field in fields {
            code.push_str("        _hp_v.varyings.");
            code.push_str(&field.name);
            code.push_str(",\n");
        }
    }
    code.push_str("    );\n");
    code.push_str("}\n\n");

    code.push_str("@fragment\n");
    let (postamble_fragment_call_start, postamble_fragment_call_end) =
        if let Some(fields) = varyings {
            code.push_str("fn _hp_fs_main(_hp_in: _HpVsOut) -> _HpFsOut {\n");
            code.push_str("    let _hp_varyings = Varyings(");
            for idx in 0..fields.len() {
                if idx > 0 {
                    code.push_str(", ");
                }
                code.push_str(&format!("_hp_in._hp_v{idx}"));
            }
            code.push_str(");\n");
            let start = code.len();
            code.push_str("    let _hp_shaded: vec4f = fragment(_hp_varyings);\n");
            let end = code.len();
            (start, end)
        } else {
            code.push_str("fn _hp_fs_main() -> _HpFsOut {\n");
            let start = code.len();
            code.push_str("    let _hp_shaded: vec4f = fragment();\n");
            let end = code.len();
            (start, end)
        };
    code.push_str("    let _hp_a = clamp(_hp_shaded.a, 0.0, 1.0);\n");
    code.push_str("    if (_hp_a <= 0.0) {\n");
    code.push_str("        discard;\n");
    code.push_str("    }\n");
    code.push_str("    let _hp_tag = vec4f(f32(_hp_render.dither_tag) / 255.0, 0.0, 0.0, 1.0);\n");
    code.push_str("    if (_hp_render.highlight_mode >= 0.5) {\n");
    code.push_str("        return _HpFsOut(\n");
    code.push_str("            vec4f(_hp_render.highlight_rgb.rgb, _hp_a),\n");
    code.push_str("            vec4f(1.0, 0.0, 0.0, _hp_a),\n");
    code.push_str("            _hp_tag,\n");
    code.push_str("        );\n");
    code.push_str("    }\n");
    code.push_str("    let _hp_rgb = clamp(_hp_shaded.rgb, vec3f(0.0), vec3f(1.0));\n");
    code.push_str("    let _hp_luma = dot(_hp_rgb, vec3f(0.299, 0.587, 0.114));\n");
    code.push_str("    let _hp_gray = round(_hp_luma * 127.0) / 127.0;\n");
    code.push_str("    return _HpFsOut(\n");
    code.push_str("        vec4f(_hp_gray, _hp_gray, _hp_gray, _hp_a),\n");
    code.push_str("        vec4f(0.0, 0.0, 0.0, _hp_a),\n");
    code.push_str("        _hp_tag,\n");
    code.push_str("    );\n");
    code.push_str("}\n\n");
    code.push_str(SHADER_LIB_WGSL);

    WrappedRenderWgsl {
        code,
        vertex_mode,
        user_byte_start,
        user_byte_end,
        postamble_vertex_call_start,
        postamble_vertex_call_end,
        postamble_quad_vertex_call_start,
        postamble_quad_vertex_call_end,
        postamble_fragment_call_start,
        postamble_fragment_call_end,
        has_varyings,
        vs_out_field_spans,
        buffer_visibilities: vec![BufferStageVisibility::NONE; buffers.len()],
        texture_visibilities: vec![BufferStageVisibility::NONE; textures.len()],
    }
}

fn map_render_span_to_error(
    user_source: &str,
    wrapped: &WrappedRenderWgsl,
    span_start: Option<usize>,
    raw_message: String,
) -> ShaderError {
    if let Some(pos) = span_start {
        if pos >= wrapped.user_byte_start && pos <= wrapped.user_byte_end {
            let rel = pos - wrapped.user_byte_start;
            let (line, col, snippet) = byte_offset_to_line_col(user_source, rel);
            let message = if (raw_message.contains("`canvas`") || raw_message.contains("'canvas'"))
                && (raw_message.contains("no definition") || raw_message.contains("not found"))
            {
                format!("{raw_message} ('canvas(uv)' is only available in PixelShader)")
            } else {
                raw_message
            };
            return ShaderError {
                kind: ShaderKind::Render,
                message,
                line: Some(line),
                column: Some(col),
                snippet,
            };
        }
        for (range, user_off) in &wrapped.vs_out_field_spans {
            if pos >= range.start && pos < range.end {
                let (line, col, snippet) = byte_offset_to_line_col(user_source, *user_off);
                return ShaderError {
                    kind: ShaderKind::Render,
                    message: raw_message,
                    line: Some(line),
                    column: Some(col),
                    snippet,
                };
            }
        }
        if (pos >= wrapped.postamble_vertex_call_start && pos <= wrapped.postamble_vertex_call_end)
            || (pos >= wrapped.postamble_quad_vertex_call_start
                && pos <= wrapped.postamble_quad_vertex_call_end)
        {
            let msg = if raw_message.contains("vertex")
                && (raw_message.contains("no definition") || raw_message.contains("not found"))
            {
                "missing required function 'fn vertex(index: u32, instance: u32) -> Vertex'"
                    .to_string()
            } else {
                format!("expected 'fn vertex(index: u32, instance: u32) -> Vertex' ({raw_message})")
            };
            return ShaderError {
                kind: ShaderKind::Render,
                message: msg,
                line: None,
                column: None,
                snippet: None,
            };
        }
        if pos >= wrapped.postamble_fragment_call_start
            && pos <= wrapped.postamble_fragment_call_end
        {
            let expected = if wrapped.has_varyings {
                "fn fragment(v: Varyings) -> vec4f"
            } else {
                "fn fragment() -> vec4f"
            };
            let msg = if raw_message.contains("fragment")
                && (raw_message.contains("no definition") || raw_message.contains("not found"))
            {
                format!("missing required function '{expected}'")
            } else {
                format!("expected '{expected}' ({raw_message})")
            };
            return ShaderError {
                kind: ShaderKind::Render,
                message: msg,
                line: None,
                column: None,
                snippet: None,
            };
        }
    }
    ShaderError {
        kind: ShaderKind::Render,
        message: raw_message,
        line: None,
        column: None,
        snippet: None,
    }
}

fn split_uniforms_and_textures(
    uniforms: &[(String, UniformValue)],
) -> (Vec<(String, UniformValue)>, Vec<ShaderTextureSlot>) {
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
    (scalar_uniforms, textures)
}

/// Validate [`RenderShader`] WGSL source and declared custom uniforms with
/// `naga` using the exact same wrapping, `Varyings` flattening, clip-space
/// detection, built-in helper library, and error mapping as [`RenderShader::new`].
pub fn validate_render_wgsl(
    user_source: &str,
    uniforms: &[(String, UniformValue)],
) -> Result<(), ShaderError> {
    let (scalar_uniforms, textures) = split_uniforms_and_textures(uniforms);
    wrap_and_validate_render(user_source, &scalar_uniforms, &[], &textures).map(|_| ())
}

/// Validate [`RenderShader`] WGSL source with custom uniforms and bound storage
/// buffer declarations (`(name, elem_kind)`).
pub fn validate_render_wgsl_with_buffers(
    user_source: &str,
    uniforms: &[(String, UniformValue)],
    buffers: &[(String, BufferElementKind)],
) -> Result<(), ShaderError> {
    let (scalar_uniforms, textures) = split_uniforms_and_textures(uniforms);
    let slots: Vec<ShaderBufferSlot> = buffers
        .iter()
        .map(|(name, elem_kind)| ShaderBufferSlot {
            name: name.clone(),
            buffer_id: 0,
            elem_kind: *elem_kind,
            writable: false,
        })
        .collect();
    wrap_and_validate_render(user_source, &scalar_uniforms, &slots, &textures).map(|_| ())
}

fn validate_render_with_mode(
    user_source: &str,
    uniforms: &[(String, UniformValue)],
    buffers: &[ShaderBufferSlot],
    textures: &[ShaderTextureSlot],
    varyings: Option<&[VaryingField]>,
    vertex_mode: VertexMode,
) -> Result<WrappedRenderWgsl, (bool, ShaderError)> {
    let mut wrapped = wrap_render_wgsl(
        user_source,
        uniforms,
        buffers,
        textures,
        varyings,
        vertex_mode,
    );

    let module = match naga::front::wgsl::parse_str(&wrapped.code) {
        Ok(m) => m,
        Err(err) => {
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
            return Err((
                false,
                map_render_span_to_error(user_source, &wrapped, best_pos, full_msg),
            ));
        }
    };

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    let info = match validator.validate(&module) {
        Ok(info) => info,
        Err(err) => {
            let mut best_pos: Option<usize> = None;
            let mut best_user_len: Option<usize> = None;
            for (span, _) in err.spans() {
                if let Some(range) = span.to_range() {
                    let in_user = range.start >= wrapped.user_byte_start
                        && range.start <= wrapped.user_byte_end;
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
            return Err((
                true,
                map_render_span_to_error(
                    user_source,
                    &wrapped,
                    best_pos,
                    format_validation_error(err.as_inner()),
                ),
            ));
        }
    };

    // Derive per-buffer and per-texture stage visibility from naga's call-graph
    // global usage analysis.
    let buf_count = buffers.len();
    let mut buf_vis = vec![BufferStageVisibility::NONE; buf_count];
    let mut tex_vis = vec![BufferStageVisibility::NONE; textures.len()];
    for (ep_idx, ep) in module.entry_points.iter().enumerate() {
        let ep_info = info.get_entry_point(ep_idx);
        for (gv_handle, gv) in module.global_variables.iter() {
            let Some(binding) = &gv.binding else {
                continue;
            };
            if binding.group == 1 && !ep_info[gv_handle].is_empty() {
                let b_idx = binding.binding as usize;
                let target = if b_idx < buf_count {
                    Some(&mut buf_vis[b_idx])
                } else {
                    let t_slot = (b_idx - buf_count) / 2;
                    tex_vis.get_mut(t_slot)
                };
                if let Some(vis) = target {
                    match ep.stage {
                        naga::ShaderStage::Vertex => vis.vertex = true,
                        naga::ShaderStage::Fragment => vis.fragment = true,
                        _ => {}
                    }
                }
            }
        }
    }
    wrapped.buffer_visibilities = buf_vis;
    wrapped.texture_visibilities = tex_vis;

    Ok(wrapped)
}

pub(crate) fn wrap_and_validate_render(
    user_source: &str,
    uniforms: &[(String, UniformValue)],
    buffers: &[ShaderBufferSlot],
    textures: &[ShaderTextureSlot],
) -> Result<WrappedRenderWgsl, ShaderError> {
    validate_source_length(user_source, ShaderKind::Render)?;
    validate_uniforms(uniforms, ShaderKind::Render)?;
    validate_buffer_slots(buffers, ShaderKind::Render)?;
    validate_texture_slots(textures, buffers, ShaderKind::Render)?;
    let varyings = scan_render_source(user_source)?;

    match validate_render_with_mode(
        user_source,
        uniforms,
        buffers,
        textures,
        varyings.as_deref(),
        VertexMode::Pixel,
    ) {
        Ok(wrapped) => Ok(wrapped),
        Err((pixel_parsed, pixel_err)) => match validate_render_with_mode(
            user_source,
            uniforms,
            buffers,
            textures,
            varyings.as_deref(),
            VertexMode::Clip,
        ) {
            Ok(wrapped) => Ok(wrapped),
            Err((clip_parsed, clip_err)) => {
                let is_vertex_pos_mismatch = |err: &ShaderError| -> bool {
                    let snippet_has_vertex = err
                        .snippet
                        .as_deref()
                        .is_some_and(|s| s.contains("Vertex(") || s.contains(".pos"));
                    let msg_is_type = err.message.contains("Composing")
                        || err.message.contains("component type")
                        || err.message.contains("does not match")
                        || err.message.contains("Store")
                        || err.message.contains("Vertex");
                    snippet_has_vertex && msg_is_type
                };
                // Prefer Clip-mode error only when Pixel mode tripped on a
                // `Vertex(vec4f, ...)` type mismatch (or failed parsing while
                // Clip mode parsed) and Clip mode did NOT trip on `Vertex(...)`.
                let prefer_clip = (clip_parsed && !pixel_parsed)
                    || (is_vertex_pos_mismatch(&pixel_err) && !is_vertex_pos_mismatch(&clip_err));
                if prefer_clip {
                    Err(clip_err)
                } else {
                    Err(pixel_err)
                }
            }
        },
    }
}

fn pack_render_params(quad_size: f32, highlight_rgba: Option<[f32; 4]>, dither_tag: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    let safe_quad = if quad_size.is_finite() {
        quad_size.max(0.0)
    } else {
        0.0
    };
    let (mode, rgba) = match highlight_rgba {
        Some(c) => (1.0f32, c),
        None => (0.0f32, [0.0; 4]),
    };
    out.extend_from_slice(&safe_quad.to_le_bytes());
    out.extend_from_slice(&mode.to_le_bytes());
    out.extend_from_slice(&u32::from(dither_tag).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for v in rgba {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

impl Context {
    /// Draw geometry with a [`RenderShader`] using `topology`, `vertex_count`,
    /// and `instance_count`. Enforces per-draw and per-frame safety caps (logging
    /// once and skipping the draw when exceeded).
    pub fn draw_render_shader(
        &mut self,
        shader: &RenderShader,
        topology: PrimitiveTopology,
        vertex_count: u32,
        instance_count: u32,
    ) {
        self.draw_render_shader_with_size(shader, topology, vertex_count, instance_count, 0.0);
    }

    pub(crate) fn draw_render_shader_with_size(
        &mut self,
        shader: &RenderShader,
        topology: PrimitiveTopology,
        vertex_count: u32,
        instance_count: u32,
        quad_size: f32,
    ) {
        if shader.is_empty() {
            return;
        }
        let key = shader.cache_key();
        if let Some(err) = shader.error() {
            self.report_shader_error_once(key, err);
            return;
        }
        let Some(wgsl) = shader.wrapped_wgsl().map(str::to_string) else {
            return;
        };
        let Some(visibilities) = shader.buffer_visibilities() else {
            return;
        };
        let Some(tex_visibilities) = shader.texture_visibilities() else {
            return;
        };
        let clip_space = shader.is_clip_space();

        if vertex_count == 0 || instance_count == 0 {
            return;
        }
        if topology == PrimitiveTopology::Quads && (!quad_size.is_finite() || quad_size <= 0.0) {
            return;
        }

        // Resolve bound storage buffers
        let mut resolved_buffers = Vec::with_capacity(shader.buffers.len());
        for (slot, &vis) in shader.buffers.iter().zip(visibilities.iter()) {
            let Some(idx) = slot.buffer_id.checked_sub(1).map(|i| i as usize) else {
                self.report_limit_once(
                    ShaderLimitKind::BufferUnbound,
                    key,
                    format!(
                        "render shader skipped: buffer '{}' is empty or uninitialized",
                        slot.name
                    ),
                );
                return;
            };
            let Some(hb) = self.host_buffers.get(idx) else {
                self.report_limit_once(
                    ShaderLimitKind::BufferUnbound,
                    key,
                    format!(
                        "render shader skipped: buffer '{}' does not exist on this context",
                        slot.name
                    ),
                );
                return;
            };
            if hb.elem_kind != slot.elem_kind {
                self.report_limit_once(
                    ShaderLimitKind::BufferUnbound,
                    key,
                    format!(
                        "render shader skipped: buffer '{}' element type mismatch",
                        slot.name
                    ),
                );
                return;
            }
            resolved_buffers.push(BufferBinding {
                buffer_idx: idx,
                writable: false,
                visibility: vis,
            });
        }

        // Resolve bound user textures
        let mut resolved_textures = Vec::with_capacity(shader.textures.len());
        for (slot, &vis) in shader.textures.iter().zip(tex_visibilities.iter()) {
            let Some(idx) = slot.texture_id.checked_sub(1).map(|i| i as usize) else {
                self.report_limit_once(
                    ShaderLimitKind::TextureUnbound,
                    key,
                    format!(
                        "render shader skipped: texture '{}' is empty or uninitialized",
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
                        "render shader skipped: texture '{}' does not exist on this context",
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
                visibility: vis,
            });
        }

        if vertex_count > MAX_DRAW_VERTICES {
            self.report_limit_once(
                ShaderLimitKind::DrawVertices,
                key,
                format!(
                    "render shader limit exceeded: vertex_count {vertex_count} exceeds maximum {MAX_DRAW_VERTICES}; skipping draw"
                ),
            );
            return;
        }
        if instance_count > MAX_DRAW_INSTANCES {
            self.report_limit_once(
                ShaderLimitKind::DrawInstances,
                key,
                format!(
                    "render shader limit exceeded: instance_count {instance_count} exceeds maximum {MAX_DRAW_INSTANCES}; skipping draw"
                ),
            );
            return;
        }
        let total_vertices = u64::from(vertex_count) * u64::from(instance_count);
        if total_vertices > MAX_DRAW_TOTAL_VERTICES {
            self.report_limit_once(
                ShaderLimitKind::DrawTotalVertices,
                key,
                format!(
                    "render shader limit exceeded: vertex_count * instance_count ({total_vertices}) exceeds maximum {MAX_DRAW_TOTAL_VERTICES}; skipping draw"
                ),
            );
            return;
        }
        if self.frame_gpu_passes >= MAX_GPU_PASSES_PER_FRAME {
            self.report_limit_once(
                ShaderLimitKind::FrameGpuPasses,
                key,
                format!(
                    "shader limit exceeded: maximum {MAX_GPU_PASSES_PER_FRAME} GPU shader passes per frame; skipping draw"
                ),
            );
            return;
        }
        if self.frame_vertex_invocations.saturating_add(total_vertices) > MAX_FRAME_VERTICES {
            self.report_limit_once(
                ShaderLimitKind::FrameVertices,
                key,
                format!(
                    "render shader limit exceeded: total vertex invocations per frame exceeds maximum {MAX_FRAME_VERTICES}; skipping draw"
                ),
            );
            return;
        }

        self.frame_gpu_passes += 1;
        self.frame_vertex_invocations += total_vertices;

        let highlight_rgba = shader
            .highlight_color
            .map(|c| self.lock_highlight_color(c).rgba());
        let dither_tag = self.active_dither_tag();
        let builtins = self.capture_builtin_uniforms();
        let uniform_bytes = shader.pack_uniforms(builtins);
        let render_params_bytes = pack_render_params(quad_size, highlight_rgba, dither_tag);

        self.flush_geometry_step();
        self.render_steps
            .push(PendingRenderStep::Render(RenderShaderDraw {
                key,
                wgsl,
                uniform_bytes,
                render_params_bytes,
                buffers: resolved_buffers,
                textures: resolved_textures,
                clip_space,
                topology,
                vertex_count,
                instance_count,
            }));
    }

    /// Draw `count` 1x1 pixel points using `shader` (`PrimitiveTopology::Points`).
    pub fn draw_points(&mut self, shader: &RenderShader, count: u32) {
        self.draw_render_shader(shader, PrimitiveTopology::Points, count, 1);
    }

    /// Draw `vertex_count` vertices as line segments (`PrimitiveTopology::Lines`, 2 vertices per line).
    pub fn draw_lines(&mut self, shader: &RenderShader, vertex_count: u32) {
        self.draw_render_shader(shader, PrimitiveTopology::Lines, vertex_count, 1);
    }

    /// Draw `vertex_count` vertices as triangles (`PrimitiveTopology::Triangles`, 3 vertices per triangle).
    pub fn draw_triangles(&mut self, shader: &RenderShader, vertex_count: u32) {
        self.draw_render_shader(shader, PrimitiveTopology::Triangles, vertex_count, 1);
    }

    /// Instanced point draw: invokes `vertex(index, instance)` for `0..vertex_count` x `0..instances`.
    pub fn draw_points_instanced(
        &mut self,
        shader: &RenderShader,
        vertex_count: u32,
        instances: u32,
    ) {
        self.draw_render_shader(shader, PrimitiveTopology::Points, vertex_count, instances);
    }

    /// Instanced line-list draw: invokes `vertex(index, instance)` for `0..vertex_count` x `0..instances`.
    pub fn draw_lines_instanced(
        &mut self,
        shader: &RenderShader,
        vertex_count: u32,
        instances: u32,
    ) {
        self.draw_render_shader(shader, PrimitiveTopology::Lines, vertex_count, instances);
    }

    /// Instanced triangle-list draw: invokes `vertex(index, instance)` for `0..vertex_count` x `0..instances`.
    pub fn draw_triangles_instanced(
        &mut self,
        shader: &RenderShader,
        vertex_count: u32,
        instances: u32,
    ) {
        self.draw_render_shader(
            shader,
            PrimitiveTopology::Triangles,
            vertex_count,
            instances,
        );
    }

    /// Expand each of `count` vertices into a square of `quad_size` canvas pixels
    /// centered on the vertex, copying its `Varyings` to all four corners.
    pub fn draw_quads(&mut self, shader: &RenderShader, count: u32, quad_size: f32) {
        self.draw_render_shader_with_size(shader, PrimitiveTopology::Quads, count, 1, quad_size);
    }

    /// Instanced sized-quad draw: expands each `(index, instance)` vertex into a
    /// square of `quad_size` canvas pixels centered on the vertex.
    pub fn draw_quads_instanced(
        &mut self,
        shader: &RenderShader,
        vertex_count: u32,
        instances: u32,
        quad_size: f32,
    ) {
        self.draw_render_shader_with_size(
            shader,
            PrimitiveTopology::Quads,
            vertex_count,
            instances,
            quad_size,
        );
    }

    /// Host-side helper for wasm guests (`hp_render_shader_new`): create a render
    /// shader from WGSL source and return its 1-based handle (`0` is reserved for empty).
    pub fn render_shader_new(&mut self, source: &str) -> u32 {
        let shader = RenderShader::new(source);
        self.host_render_shaders.push(shader);
        self.host_render_shaders.len() as u32
    }

    /// Host-side helper for wasm guests (`hp_render_shader_uniform`): declare a custom
    /// uniform with its initial value on the render shader identified by `id`.
    pub fn render_shader_uniform(&mut self, id: u32, name: &str, value: UniformValue) {
        if let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_render_shaders.get_mut(idx as usize))
        {
            shader.add_uniform(name, value);
        }
    }

    /// Host-side helper for wasm guests (`hp_render_shader_set`): update an existing
    /// custom uniform on the render shader identified by `id`.
    pub fn render_shader_set(&mut self, id: u32, name: &str, value: UniformValue) {
        if let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_render_shaders.get_mut(idx as usize))
        {
            shader.set(name, value);
        }
    }

    /// Host-side helper for wasm guests (`hp_render_shader_buffer`): bind a
    /// read-only storage buffer to the render shader identified by `id`.
    pub fn render_shader_buffer(&mut self, id: u32, name: &str, buf_id: u32) {
        let buf = self.host_buffer_handle(buf_id).unwrap_or_default();
        if let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_render_shaders.get_mut(idx as usize))
        {
            shader.add_buffer(name, &buf);
        }
    }

    /// Host-side helper for wasm guests (`hp_render_shader_set_buffer`): swap a
    /// buffer binding on the render shader identified by `id`.
    pub fn render_shader_set_buffer(&mut self, id: u32, name: &str, buf_id: u32) {
        let buf = self.host_buffer_handle(buf_id).unwrap_or_default();
        if let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_render_shaders.get_mut(idx as usize))
        {
            shader.set_buffer(name, &buf);
        }
    }

    /// Host-side helper for wasm guests (`hp_render_shader_highlight`): enable
    /// highlighted spot-color output on the render shader identified by `id`.
    pub fn render_shader_highlight(&mut self, id: u32, color: HighlightColor) {
        if let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_render_shaders.get_mut(idx as usize))
        {
            shader.add_highlight(color);
        }
    }

    /// Host-side helper for wasm guests (`hp_draw_render_shader`): draw with the
    /// render shader identified by `id`.
    pub fn draw_render_shader_id(
        &mut self,
        id: u32,
        topology: PrimitiveTopology,
        vertex_count: u32,
        instance_count: u32,
    ) {
        let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_render_shaders.get(idx as usize))
            .cloned()
        else {
            return;
        };
        self.draw_render_shader(&shader, topology, vertex_count, instance_count);
    }

    /// Host-side helper for wasm guests (`hp_draw_render_shader_quads`): draw
    /// sized quads with the render shader identified by `id`.
    pub fn draw_render_shader_quads_id(
        &mut self,
        id: u32,
        vertex_count: u32,
        instance_count: u32,
        size: f32,
    ) {
        let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_render_shaders.get(idx as usize))
            .cloned()
        else {
            return;
        };
        self.draw_render_shader_with_size(
            &shader,
            PrimitiveTopology::Quads,
            vertex_count,
            instance_count,
            size,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::{
        render_frame_to_rgba, render_frame_to_rgba_cpu, with_test_device, RenderStep, Renderer,
    };
    use crate::{DitherAlgorithm, HighlightColor, PixelShader};

    const SIMPLE_NO_VARYINGS: &str = r#"
fn vertex(index: u32, instance: u32) -> Vertex {
    return Vertex(vec2f(f32(index), f32(instance)));
}

fn fragment() -> vec4f {
    return vec4f(1.0, 1.0, 1.0, 1.0);
}
"#;

    const SIMPLE_WITH_VARYINGS: &str = r#"
struct Varyings {
    bright: f32,
    id: u32,
}

fn vertex(index: u32, instance: u32) -> Vertex {
    return Vertex(vec2f(f32(index), f32(instance)), Varyings(0.5, instance));
}

fn fragment(v: Varyings) -> vec4f {
    let bump = select(0.0, 0.25, v.id > 0u);
    return vec4f(vec3f(v.bright + bump), 1.0);
}
"#;

    #[test]
    fn pixel_to_clip_maps_canvas_space_to_ndc() {
        let eps = 1e-6;
        let near =
            |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() < eps && (a[1] - b[1]).abs() < eps;

        // Top-left origin (0, 0) -> (-1, +1)
        assert!(near(pixel_to_clip([0.0, 0.0], [128.0, 128.0]), [-1.0, 1.0]));
        // Bottom-right (w, h) -> (+1, -1)
        assert!(near(
            pixel_to_clip([128.0, 128.0], [128.0, 128.0]),
            [1.0, -1.0]
        ));
        // Center (w/2, h/2) -> (0, 0)
        assert!(near(
            pixel_to_clip([64.0, 64.0], [128.0, 128.0]),
            [0.0, 0.0]
        ));
        // Bottom-left (0, h) -> (-1, -1)
        assert!(near(
            pixel_to_clip([0.0, 64.0], [128.0, 64.0]),
            [-1.0, -1.0]
        ));
        // Top-right (w, 0) -> (+1, +1)
        assert!(near(pixel_to_clip([128.0, 0.0], [128.0, 64.0]), [1.0, 1.0]));
        // Non-square pixel center (0.5, 0.5) on 4x2 canvas -> (-0.75, +0.5)
        assert!(near(pixel_to_clip([0.5, 0.5], [4.0, 2.0]), [-0.75, 0.5]));
    }

    #[test]
    fn render_shader_validates_with_and_without_varyings_and_integer_flat() {
        let s1 = RenderShader::new(SIMPLE_NO_VARYINGS);
        assert!(s1.is_valid(), "no-varyings shader failed: {:?}", s1.error());

        let s2 = RenderShader::new(SIMPLE_WITH_VARYINGS);
        assert!(s2.is_valid(), "varyings shader failed: {:?}", s2.error());
        let wrapped = s2.wrapped_wgsl().unwrap();
        assert!(
            wrapped.contains("@location(0) _hp_v0: f32,"),
            "float varying should not have @interpolate(flat): {wrapped}"
        );
        assert!(
            wrapped.contains("@location(1) @interpolate(flat) _hp_v1: u32,"),
            "integer varying must have @interpolate(flat): {wrapped}"
        );

        // Exercise all supported scalar & vector varying forms including generic syntax
        let all_types = RenderShader::new(
            r#"
            struct Varyings {
                a: f32,
                b: vec2<f32>,
                c: vec3f,
                d: vec4< f32 >,
                e: i32,
                f: vec2<i32>,
                g: vec3u,
                h: vec4<u32>,
            }
            fn vertex(index: u32, instance: u32) -> Vertex {
                return Vertex(
                    vec2f(0.0, 0.0),
                    Varyings(
                        1.0,
                        vec2f(0.0, 1.0),
                        vec3f(0.0),
                        vec4f(1.0),
                        -1,
                        vec2i(1, 2),
                        vec3u(1u),
                        vec4u(2u),
                    ),
                );
            }
            fn fragment(v: Varyings) -> vec4f {
                let k = f32(v.e + v.f.x) + f32(v.g.x + v.h.x);
                return vec4f(v.c + vec3f(v.a + v.b.x + v.d.x + k * 0.0), 1.0);
            }
            "#,
        );
        assert!(
            all_types.is_valid(),
            "all varying types should validate: {:?}",
            all_types.error()
        );
    }

    #[test]
    fn render_shader_error_line_and_column_are_user_relative() {
        // Undefined identifier on line 3
        let src = "\nfn vertex(index: u32, instance: u32) -> Vertex {\n    let x = nope;\n    return Vertex(vec2f(0.0, 0.0));\n}\nfn fragment() -> vec4f { return vec4f(1.0); }\n";
        let shader = RenderShader::new(src);
        let err = shader.error().expect("undefined identifier must fail");
        assert_eq!(err.line, Some(3), "expected line 3, got: {err}");
        assert!(err.column.is_some());
        assert!(
            err.to_string().starts_with("render shader error (line 3,"),
            "Display should use 'render shader error' prefix: {err}"
        );

        // Return type mismatch inside fragment on line 5
        let ret_src = "fn vertex(index: u32, instance: u32) -> Vertex {\n    return Vertex(vec2f(0.0, 0.0));\n}\nfn fragment() -> vec4f {\n    return vec3f(1.0, 1.0, 1.0);\n}\n";
        let err2 = validate_render_wgsl(ret_src, &[]).expect_err("vec3f return must fail");
        assert_eq!(err2.line, Some(5), "expected line 5, got: {err2}");
        assert!(err2.column.is_some());
    }

    #[test]
    fn render_shader_missing_and_mismatched_entry_points() {
        // Missing vertex
        let no_vs = RenderShader::new("fn fragment() -> vec4f { return vec4f(1.0); }\n");
        let err = no_vs.error().expect("missing vertex must fail");
        assert!(
            err.message.contains("vertex"),
            "missing vertex error should mention 'vertex': {err}"
        );

        // Missing fragment (no Varyings)
        let no_fs = RenderShader::new(
            "fn vertex(index: u32, instance: u32) -> Vertex { return Vertex(vec2f(0.0)); }\n",
        );
        let err2 = no_fs.error().expect("missing fragment must fail");
        assert!(
            err2.message.contains("fn fragment() -> vec4f"),
            "missing fragment error should mention 0-arg signature: {err2}"
        );

        // Missing fragment (with Varyings)
        let no_fs_v = RenderShader::new(
            "struct Varyings { a: f32 }\nfn vertex(index: u32, instance: u32) -> Vertex { return Vertex(vec2f(0.0), Varyings(1.0)); }\n",
        );
        let err3 = no_fs_v
            .error()
            .expect("missing fragment with Varyings must fail");
        assert!(
            err3.message.contains("fn fragment(v: Varyings) -> vec4f"),
            "missing fragment error with Varyings should mention Varyings signature: {err3}"
        );

        // Wrong vertex argument count
        let bad_vs = RenderShader::new(
            "fn vertex(index: u32) -> Vertex { return Vertex(vec2f(0.0)); }\nfn fragment() -> vec4f { return vec4f(1.0); }\n",
        );
        let err4 = bad_vs.error().expect("wrong vertex signature must fail");
        assert!(err4.message.contains("vertex"), "got: {err4}");
    }

    #[test]
    fn render_shader_rejects_bad_varyings_reserved_names_and_attributes() {
        // Unsupported Varying field type (`bool`) on line 3
        let bad_bool = "struct Varyings {\n    ok: f32,\n    flag: bool,\n}\nfn vertex(index: u32, instance: u32) -> Vertex { return Vertex(vec2f(0.0), Varyings(1.0, true)); }\nfn fragment(v: Varyings) -> vec4f { return vec4f(1.0); }\n";
        let err = RenderShader::new(bad_bool)
            .error()
            .cloned()
            .expect("bool varying must fail");
        assert_eq!(err.line, Some(3), "expected line 3 for bool varying: {err}");
        assert!(
            err.message.contains("bool") && err.message.contains("flag"),
            "got: {err}"
        );

        // Unsupported Varying field type (`mat2x2f`)
        let bad_mat = "struct Varyings {\n    m: mat2x2f,\n}\nfn vertex(index: u32, instance: u32) -> Vertex { return Vertex(vec2f(0.0), Varyings(mat2x2f())); }\nfn fragment(v: Varyings) -> vec4f { return vec4f(1.0); }\n";
        let err_mat = RenderShader::new(bad_mat)
            .error()
            .cloned()
            .expect("mat2x2f varying must fail");
        assert_eq!(err_mat.line, Some(2), "got: {err_mat}");

        // > 8 Varying fields: 9th field on line 10
        let too_many = "struct Varyings {\n    f0: f32,\n    f1: f32,\n    f2: f32,\n    f3: f32,\n    f4: f32,\n    f5: f32,\n    f6: f32,\n    f7: f32,\n    f8: f32,\n}\nfn vertex(index: u32, instance: u32) -> Vertex { return Vertex(vec2f(0.0), Varyings(0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0)); }\nfn fragment(v: Varyings) -> vec4f { return vec4f(1.0); }\n";
        let err_many = RenderShader::new(too_many)
            .error()
            .cloned()
            .expect(">8 fields must fail");
        assert_eq!(
            err_many.line,
            Some(10),
            "9th field should report line 10: {err_many}"
        );
        assert!(err_many.message.contains("8"), "got: {err_many}");

        // Empty struct Varyings
        let empty_v = "struct Varyings {}\nfn vertex(index: u32, instance: u32) -> Vertex { return Vertex(vec2f(0.0)); }\nfn fragment() -> vec4f { return vec4f(1.0); }\n";
        assert!(RenderShader::new(empty_v).error().is_some());

        // Attribute inside struct Varyings
        let attr_v = "struct Varyings {\n    @location(0) a: f32,\n}\nfn vertex(index: u32, instance: u32) -> Vertex { return Vertex(vec2f(0.0), Varyings(1.0)); }\nfn fragment(v: Varyings) -> vec4f { return vec4f(1.0); }\n";
        let err_attr_v = RenderShader::new(attr_v)
            .error()
            .cloned()
            .expect("attr in Varyings must fail");
        assert_eq!(err_attr_v.line, Some(2), "got: {err_attr_v}");

        // User-defined struct Vertex
        let user_vertex = "// comment\nstruct Vertex { pos: vec2f }\nfn vertex(index: u32, instance: u32) -> Vertex { return Vertex(vec2f(0.0)); }\nfn fragment() -> vec4f { return vec4f(1.0); }\n";
        let err_v = RenderShader::new(user_vertex)
            .error()
            .cloned()
            .expect("struct Vertex must fail");
        assert_eq!(err_v.line, Some(2), "got: {err_v}");
        assert!(err_v.message.contains("Vertex"), "got: {err_v}");

        // User-supplied @vertex attribute
        let user_attr = "@vertex\nfn vertex(index: u32, instance: u32) -> Vertex { return Vertex(vec2f(0.0)); }\nfn fragment() -> vec4f { return vec4f(1.0); }\n";
        let err_a = RenderShader::new(user_attr)
            .error()
            .cloned()
            .expect("@vertex must fail");
        assert_eq!(err_a.line, Some(1), "got: {err_a}");
        assert!(err_a.message.contains("@vertex"), "got: {err_a}");
    }

    #[test]
    fn render_shader_helper_collisions_and_no_canvas() {
        for helper in ["simplex2d", "sdf_circle", "hash12", "remap", "fbm_loop2d"] {
            let src = format!(
                "// fn {helper}()\nfn {helper}(x: f32) -> f32 {{ return x; }}\n{SIMPLE_NO_VARYINGS}"
            );
            let err = RenderShader::new(src)
                .error()
                .cloned()
                .unwrap_or_else(|| panic!("expected collision for '{helper}'"));
            assert_eq!(
                err.line,
                Some(2),
                "collision for '{helper}' must report line 2: {err}"
            );
            assert!(
                err.message.contains("built-in helper") && err.message.contains(helper),
                "got: {err}"
            );
        }

        // Calling canvas(uv) in RenderShader must fail at the user line and mention PixelShader
        let uses_canvas = "fn vertex(index: u32, instance: u32) -> Vertex { return Vertex(vec2f(0.0)); }\nfn fragment() -> vec4f {\n    return canvas(vec2f(0.5, 0.5));\n}\n";
        let err = RenderShader::new(uses_canvas)
            .error()
            .cloned()
            .expect("canvas(uv) must not be available in RenderShader");
        assert_eq!(err.line, Some(3), "got: {err}");
        assert!(err.message.contains("PixelShader"), "got: {err}");

        // Defining a user helper named `canvas` is allowed in RenderShader (not injected)
        let own_canvas = "fn canvas(x: f32) -> f32 { return x; }\nfn vertex(index: u32, instance: u32) -> Vertex { return Vertex(vec2f(canvas(1.0))); }\nfn fragment() -> vec4f { return vec4f(1.0); }\n";
        let ok = RenderShader::new(own_canvas);
        assert!(
            ok.is_valid(),
            "user fn canvas should not collide in RenderShader: {:?}",
            ok.error()
        );

        // > 64 custom uniforms rejected
        let mut s = RenderShader::new(SIMPLE_NO_VARYINGS);
        for i in 0..=crate::shader::MAX_CUSTOM_UNIFORMS {
            s = s.uniform(format!("u_{i}"), 1.0);
        }
        assert!(
            s.error().is_some(),
            "65 custom uniforms must fail validation"
        );
    }

    #[test]
    fn command_recording_preserves_order_and_enforces_caps() {
        let mut ctx = Context::new(64, 64);
        ctx.enable_log_capture();
        let rs = RenderShader::new(SIMPLE_NO_VARYINGS);
        let ps = PixelShader::new("fn shade(uv: vec2f, color: vec4f) -> vec4f { return color; }");
        assert!(rs.is_valid() && ps.is_valid());

        ctx.frame_count = 1;
        ctx.background(0);
        ctx.no_stroke();
        ctx.fill(127);
        ctx.rect(0.0, 0.0, 4.0, 4.0);
        ctx.draw_points(&rs, 10);
        ctx.draw_lines(&rs, 6);
        ctx.draw_triangles(&rs, 3);
        ctx.draw_points_instanced(&rs, 1, 8);
        ctx.draw_lines_instanced(&rs, 2, 4);
        ctx.draw_triangles_instanced(&rs, 6, 5);
        ctx.draw_shader(&ps);
        ctx.rect(8.0, 8.0, 4.0, 4.0);

        // No-ops: empty default shader and 0 vertex/instance counts
        ctx.draw_points(&RenderShader::default(), 10);
        ctx.draw_triangles(&rs, 0);
        ctx.draw_triangles_instanced(&rs, 6, 0);

        let frame = ctx.take_frame_commands();
        assert_eq!(frame.steps.len(), 9);
        assert!(matches!(frame.steps[0], RenderStep::Geometry { .. }));
        match &frame.steps[1] {
            RenderStep::Render(d) => {
                assert_eq!(
                    (d.topology, d.vertex_count, d.instance_count),
                    (PrimitiveTopology::Points, 10, 1)
                );
            }
            _ => panic!("expected Points RenderStep"),
        }
        match &frame.steps[2] {
            RenderStep::Render(d) => {
                assert_eq!(
                    (d.topology, d.vertex_count, d.instance_count),
                    (PrimitiveTopology::Lines, 6, 1)
                );
            }
            _ => panic!("expected Lines RenderStep"),
        }
        match &frame.steps[3] {
            RenderStep::Render(d) => {
                assert_eq!(
                    (d.topology, d.vertex_count, d.instance_count),
                    (PrimitiveTopology::Triangles, 3, 1)
                );
            }
            _ => panic!("expected Triangles RenderStep"),
        }
        match &frame.steps[4] {
            RenderStep::Render(d) => {
                assert_eq!(
                    (d.topology, d.vertex_count, d.instance_count),
                    (PrimitiveTopology::Points, 1, 8)
                );
            }
            _ => panic!("expected Points instanced RenderStep"),
        }
        match &frame.steps[5] {
            RenderStep::Render(d) => {
                assert_eq!(
                    (d.topology, d.vertex_count, d.instance_count),
                    (PrimitiveTopology::Lines, 2, 4)
                );
            }
            _ => panic!("expected Lines instanced RenderStep"),
        }
        match &frame.steps[6] {
            RenderStep::Render(d) => {
                assert_eq!(
                    (d.topology, d.vertex_count, d.instance_count),
                    (PrimitiveTopology::Triangles, 6, 5)
                );
            }
            _ => panic!("expected Triangles instanced RenderStep"),
        }
        assert!(matches!(frame.steps[7], RenderStep::Shader(_)));
        assert!(matches!(frame.steps[8], RenderStep::Geometry { .. }));
        assert!(ctx.take_logs().is_empty());

        // Caps: each exceeded cap logs once and skips the draw
        ctx.draw_points(&rs, MAX_DRAW_VERTICES + 1);
        ctx.draw_points(&rs, MAX_DRAW_VERTICES + 1);
        ctx.draw_points_instanced(&rs, 1, MAX_DRAW_INSTANCES + 1);
        ctx.draw_points_instanced(&rs, 1, MAX_DRAW_INSTANCES + 1);
        ctx.draw_triangles_instanced(&rs, 6, 50_000); // 300_000 > 262_144
        ctx.draw_triangles_instanced(&rs, 6, 50_000);
        let cap_frame = ctx.take_frame_commands();
        assert!(
            cap_frame.steps.is_empty(),
            "all over-cap draws must be skipped"
        );
        assert_eq!(
            ctx.take_logs().len(),
            3,
            "each cap kind must log exactly once"
        );

        // Per-frame vertex invocation cap: 4 * 262_144 = 1_048_576 allowed, 5th skipped
        for _ in 0..6 {
            ctx.draw_points_instanced(&rs, 4, 65_536); // 262_144 each
        }
        let v_frame = ctx.take_frame_commands();
        assert_eq!(v_frame.steps.len(), 4);
        assert_eq!(ctx.take_logs().len(), 1);

        // Per-frame GPU passes cap: 64 allowed, 65th+ skipped (counters reset after take_frame_commands)
        for _ in 0..70 {
            ctx.draw_points(&rs, 1);
        }
        let p_frame = ctx.take_frame_commands();
        assert_eq!(p_frame.steps.len(), MAX_GPU_PASSES_PER_FRAME as usize);
        assert_eq!(ctx.take_logs().len(), 1);
    }

    #[test]
    fn cpu_fallback_skips_render_shader_and_preserves_2d_geometry() {
        let mut h = Context::new(16, 16);
        h.enable_log_capture();
        let rs = RenderShader::new(SIMPLE_NO_VARYINGS);
        h.background(0);
        h.no_stroke();
        h.fill(127);
        h.rect(0.0, 0.0, 8.0, 16.0);
        h.draw_triangles(&rs, 3);

        let frame = h.take_frame_commands();
        let (rgba, skipped) = render_frame_to_rgba_cpu((16, 16), &frame, h.images());
        assert!(skipped, "CPU fallback must report skipped RenderShader");
        assert_eq!(&rgba[0..4], &[255, 255, 255, 255]);
        let right = (8 * 16 + 12) * 4;
        assert_eq!(&rgba[right..right + 4], &[0, 0, 0, 255]);

        h.report_cpu_shader_fallback_once();
        h.report_cpu_shader_fallback_once();
        let logs = h.take_logs();
        assert_eq!(logs.len(), 1);
        assert!(logs[0].contains("WebGPU") && logs[0].contains("RenderShader"));
    }

    #[test]
    fn gpu_render_shader_points_lines_triangles_and_instancing() {
        with_test_device(|device, queue| {
            let mut h = Context::new(32, 32);
            h.set_gpu(device.clone(), queue.clone());
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            // 1) Points at exact canvas pixel centers (Y grows down): (3.5, 5.5) and (20.5, 28.5)
            let pts = RenderShader::new(
                r#"
                fn vertex(index: u32, instance: u32) -> Vertex {
                    var positions = array<vec2f, 2>(
                        vec2f(3.5, 5.5),
                        vec2f(20.5, 28.5),
                    );
                    return Vertex(positions[index]);
                }
                fn fragment() -> vec4f {
                    return vec4f(1.0, 1.0, 1.0, 1.0);
                }
                "#,
            );
            assert!(pts.is_valid(), "{:?}", pts.error());

            h.frame_count = 1;
            h.background(0);
            h.draw_points(&pts, 2);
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
            .expect("draw_points failed");
            let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
                let i = ((y * 32 + x) * 4) as usize;
                [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
            };
            assert_eq!(px(&rgba, 3, 5), [255, 255, 255, 255]);
            assert_eq!(px(&rgba, 20, 28), [255, 255, 255, 255]);
            assert_eq!(px(&rgba, 3, 26), [0, 0, 0, 255], "Y must grow down");

            // 2) Line segment across y = 10.5 from x = 4.5 to x = 16.5
            let lines = RenderShader::new(
                r#"
                fn vertex(index: u32, instance: u32) -> Vertex {
                    let x = select(4.5, 16.5, index == 1u);
                    return Vertex(vec2f(x, 10.5));
                }
                fn fragment() -> vec4f {
                    return vec4f(1.0, 0.0, 0.0, 1.0); // pure red -> Rec. 601 luma ~76 gray
                }
                "#,
            );
            assert!(lines.is_valid(), "{:?}", lines.error());

            h.frame_count = 2;
            h.background(0);
            h.draw_lines(&lines, 2);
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
            .expect("draw_lines failed");
            let mid_line = px(&rgba, 10, 10);
            assert_eq!(mid_line[0], mid_line[1]);
            assert_eq!(mid_line[1], mid_line[2]);
            assert!(
                (mid_line[0] as i32 - 76).abs() <= 1,
                "red line should quantize to ~76 gray, got {mid_line:?}"
            );
            assert_eq!(px(&rgba, 10, 2), [0, 0, 0, 255]);

            // 3) Instanced quads with Varyings (float + flat u32) and custom uniform
            let mut quads = RenderShader::new(
                r#"
                struct Varyings {
                    bright: f32,
                    inst: u32,
                }
                fn vertex(index: u32, instance: u32) -> Vertex {
                    var corners = array<vec2f, 6>(
                        vec2f(0.0, 0.0), vec2f(6.0, 0.0), vec2f(6.0, 6.0),
                        vec2f(0.0, 0.0), vec2f(6.0, 6.0), vec2f(0.0, 6.0),
                    );
                    let base = vec2f(2.0 + f32(instance) * 10.0, 4.0);
                    let b = select(0.5, 1.0, instance == 1u) * u.gain;
                    return Vertex(base + corners[index], Varyings(b, instance));
                }
                fn fragment(v: Varyings) -> vec4f {
                    let g = select(v.bright, 1.0, v.inst == 1u && v.bright > 0.9);
                    return vec4f(vec3f(g), 1.0);
                }
                "#,
            )
            .uniform("gain", 1.0);
            assert!(quads.is_valid(), "{:?}", quads.error());
            quads.set("gain", 1.0);

            h.frame_count = 3;
            h.background(0);
            h.draw_triangles_instanced(&quads, 6, 2);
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
            .expect("draw_triangles_instanced failed");
            // Instance 0 covers [2..8, 4..10] at ~0.5 gray (~128)
            let q0 = px(&rgba, 5, 7);
            assert_eq!(q0[0], q0[1]);
            assert!(
                (q0[0] as i32 - 128).abs() <= 2,
                "instance 0 expected ~128, got {q0:?}"
            );
            // Instance 1 covers [12..18, 4..10] at white (255)
            assert_eq!(px(&rgba, 15, 7), [255, 255, 255, 255]);
            // Gap between instances stays black
            assert_eq!(px(&rgba, 9, 7), [0, 0, 0, 255]);
        });
    }

    #[test]
    fn gpu_render_shader_alpha_blending_highlight_mask_dither_and_pixel_shader() {
        with_test_device(|device, queue| {
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            // Quad covering [8..24, 8..24]: left half opaque gray (a=1), right half transparent (a=0)
            let rs = RenderShader::new(
                r#"
                struct Varyings {
                    uv: vec2f,
                }
                fn vertex(index: u32, instance: u32) -> Vertex {
                    var corners = array<vec2f, 6>(
                        vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0),
                        vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0),
                    );
                    let c = corners[index];
                    return Vertex(vec2f(8.0, 8.0) + c * 16.0, Varyings(c));
                }
                fn fragment(v: Varyings) -> vec4f {
                    if (v.uv.x < 0.5) {
                        return vec4f(0.5, 0.5, 0.5, 1.0); // opaque -> overwrites & clears highlight mask
                    }
                    return vec4f(0.5, 0.5, 0.5, 0.0); // transparent -> leaves highlight & mask untouched
                }
                "#,
            );
            assert!(rs.is_valid(), "{:?}", rs.error());

            let invert = PixelShader::new(
                "fn shade(uv: vec2f, color: vec4f) -> vec4f { return vec4f(1.0 - color.rgb, 1.0); }",
            );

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
                h.background(0);
                h.no_stroke();
                h.highlight(HighlightColor::Green); // #00ff00 over [4..28, 4..28]
                h.rect(4.0, 4.0, 24.0, 24.0);
                h.draw_triangles(&rs, 6);
                // Chain a PixelShader after RenderShader: should preserve intact highlight,
                // while processing the opaque gray area where RenderShader cleared the mask.
                h.draw_shader(&invert);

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
                .expect("render+highlight+dither failed");
                let px = |x: usize, y: usize| -> &[u8] {
                    let i = (y * 32 + x) * 4;
                    &rgba[i..i + 4]
                };

                // Left half of RenderShader quad (12, 16): opaque gray cleared highlight mask
                let opaque = px(12, 16);
                assert_eq!(
                    opaque[0], opaque[1],
                    "opaque RenderShader pixel must be achromatic gray"
                );
                assert_eq!(
                    opaque[1], opaque[2],
                    "opaque RenderShader pixel must be achromatic gray"
                );

                // Right half of RenderShader quad (20, 16): alpha=0 kept Green highlight + mask!
                assert_eq!(
                    px(20, 16),
                    &[0, 255, 0, 255],
                    "transparent RenderShader fragment must preserve highlight and mask (dither={dither_opt:?})"
                );

                // Background outside highlight (2, 2): black inverted by PixelShader -> white
                assert_eq!(px(2, 2), &[255, 255, 255, 255]);
            }
        });
    }
}

#[cfg(test)]
mod pr2_render_tests {
    use super::*;
    use crate::api::with_context;
    use crate::buffer::{Buffer, BufferStageVisibility};
    use crate::renderer::{render_frame_to_rgba, with_test_device, Renderer};
    use crate::values::{Float, Float2, Float3, Float4, Matrix2, Matrix3, Matrix4};
    use crate::{DitherAlgorithm, HighlightColor};

    #[test]
    fn render_shader_stage_visibility_analysis_traces_helpers() {
        let mut ctx = Context::new(32, 32);
        let (b_vs, b_fs, b_both) = with_context(&mut ctx, || {
            (
                Buffer::new::<Float2>(4),
                Buffer::new::<Float>(4),
                Buffer::new::<Float4>(4),
            )
        });

        let rs = RenderShader::new(
            r#"
            struct Varyings {
                idx: u32,
            }

            fn read_pos(i: u32) -> vec2f {
                return vs_only[i] + both_stages[i].xy;
            }

            fn read_luma(i: u32) -> f32 {
                return fs_only[i] * both_stages[i].w;
            }

            fn vertex(index: u32, instance: u32) -> Vertex {
                return Vertex(read_pos(index), Varyings(index));
            }

            fn fragment(v: Varyings) -> vec4f {
                let g = read_luma(v.idx);
                return vec4f(vec3f(g), 1.0);
            }
            "#,
        )
        .buffer("vs_only", &b_vs)
        .buffer("fs_only", &b_fs)
        .buffer("both_stages", &b_both);

        assert!(rs.is_valid(), "unexpected error: {:?}", rs.error());
        assert_eq!(
            rs.buffer_visibility("vs_only"),
            Some(BufferStageVisibility::VERTEX)
        );
        assert_eq!(
            rs.buffer_visibility("fs_only"),
            Some(BufferStageVisibility::FRAGMENT)
        );
        assert_eq!(
            rs.buffer_visibility("both_stages"),
            Some(BufferStageVisibility::VERTEX_FRAGMENT)
        );
    }

    #[test]
    fn render_shader_writing_to_buffer_reports_user_line_and_column() {
        let mut ctx = Context::new(32, 32);
        let buf = with_context(&mut ctx, || Buffer::new::<Float4>(4));

        let rs = RenderShader::new(
            "fn vertex(index: u32, instance: u32) -> Vertex {\n    pts[index] = vec4f(1.0);\n    return Vertex(vec2f(4.0, 4.0));\n}\nfn fragment() -> vec4f { return vec4f(1.0); }\n",
        )
        .buffer("pts", &buf);

        let err = rs
            .error()
            .expect("writing to read-only buffer in RenderShader must fail");
        assert_eq!(err.line, Some(2), "expected error on line 2, got: {err}");
        assert!(err.column.is_some(), "expected column in error, got: {err}");
    }

    #[test]
    fn render_shader_accepts_matrix_and_vec3_uniforms() {
        let rs = RenderShader::new(
            r#"
            fn vertex(index: u32, instance: u32) -> Vertex {
                let p2 = u.m2 * vec2f(f32(index), 1.0);
                let p3 = u.m3 * u.v3;
                let p4 = u.m4 * vec4f(p2, p3.z, 1.0);
                return Vertex(p4.xy);
            }
            fn fragment() -> vec4f {
                return vec4f(1.0);
            }
            "#,
        )
        .uniform("v3", Float3::new(1.0, 2.0, 3.0))
        .uniform("m2", Matrix2::identity())
        .uniform("m3", Matrix3::identity())
        .uniform("m4", Matrix4::identity());
        assert!(rs.is_valid(), "unexpected error: {:?}", rs.error());
    }

    #[test]
    fn gpu_draw_quads_and_highlight_output_behave_as_specified() {
        with_test_device(|device, queue| {
            let mut ctx = Context::new(32, 32);
            ctx.set_gpu(device.clone(), queue.clone());
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            // 1. draw_quads expands a vertex at (16, 16) into a 6x6 square centered at (16, 16)
            //    with Varyings copied to all four corners, and highlight outputs pure spot color
            //    ignoring fragment RGB while surviving Bayer dither.
            let quad_hl = RenderShader::new(
                r#"
                struct Varyings {
                    alpha: f32,
                }
                fn vertex(index: u32, instance: u32) -> Vertex {
                    return Vertex(vec2f(16.0, 16.0), Varyings(1.0));
                }
                fn fragment(v: Varyings) -> vec4f {
                    // RGB is dark gray (0.1), must be ignored in highlight mode
                    return vec4f(0.1, 0.1, 0.1, v.alpha);
                }
                "#,
            )
            .highlight(HighlightColor::Cyan);
            assert!(quad_hl.is_valid(), "{:?}", quad_hl.error());

            // Non-highlighted opaque RenderShader clears underlying highlight mask
            let clear_hl = RenderShader::new(
                r#"
                fn vertex(index: u32, instance: u32) -> Vertex {
                    return Vertex(vec2f(16.0, 16.0));
                }
                fn fragment() -> vec4f {
                    return vec4f(0.5, 0.5, 0.5, 1.0);
                }
                "#,
            );

            with_context(&mut ctx, || {
                crate::background(0);
                crate::dither(DitherAlgorithm::Bayer, 2);
                crate::draw_quads(&quad_hl, 1, 6.0);
                // Overwrite center 2x2 with non-highlighted opaque quad
                crate::draw_quads(&clear_hl, 1, 2.0);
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
            .expect("GPU draw_quads+highlight failed");

            let px = |x: u32, y: u32| -> [u8; 4] {
                let i = ((y * 32 + x) * 4) as usize;
                [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
            };

            // Inside 6x6 [13..19, 13..19] outside center 2x2 [15..17, 15..17] -> pure Cyan #00ffff
            assert_eq!(
                px(13, 13),
                [0, 255, 255, 255],
                "quad top-left corner is Cyan"
            );
            assert_eq!(
                px(18, 18),
                [0, 255, 255, 255],
                "quad bottom-right corner is Cyan"
            );
            // Outside 6x6 -> background black
            assert_eq!(px(12, 16), [0, 0, 0, 255], "outside quad stays black");
            assert_eq!(px(19, 16), [0, 0, 0, 255], "outside quad stays black");
            // Center 2x2 overwritten by non-highlighted shader -> dithered achromatic gray (0 or 255)
            let center = px(16, 16);
            assert_eq!(
                center[0], center[1],
                "center cleared highlight and became gray"
            );
            assert_eq!(
                center[1], center[2],
                "center cleared highlight and became gray"
            );
            assert!(center[0] == 0 || center[0] == 255, "dithered to 2 levels");
        });
    }
}
