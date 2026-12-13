//! Custom WGSL compute shaders ([`ComputeShader`]) dispatched in 1D, 2D, or 3D
//! with [`dispatch`](crate::dispatch), [`dispatch_2d`](crate::dispatch_2d), and
//! [`dispatch_3d`](crate::dispatch_3d).
//!
//! Users write plain `fn main(id: vec3u)` with zero WGSL entry-point or binding
//! attributes. Hipparchia wraps `main` with `@compute @workgroup_size(...)`
//! (`64` for 1D, `8x8` for 2D, `4x4x4` for 3D) and an automatic bounds check so
//! `id` never exceeds the dispatched invocation count.

use std::sync::atomic::Ordering;

use crate::buffer::{
    check_compute_buffer_aliasing, validate_buffer_slots, Buffer, BufferBinding, BufferElementKind,
    BufferStageVisibility, ShaderBufferSlot,
};
use crate::context::{Context, PendingRenderStep};
use crate::shader::{
    byte_offset_to_line_col, format_validation_error, pack_uniform_buffer, skip_ws_and_comments,
    validate_source_length, validate_uniforms, BuiltinUniforms, ShaderCacheKey, ShaderError,
    ShaderKind, ShaderLimitKind, UniformValue, BUILTIN_SHADER_LIB_NAMES, NEXT_SHADER_ID,
    SHADER_LIB_WGSL,
};
use crate::shader_render::MAX_GPU_PASSES_PER_FRAME;
use crate::texture::{
    check_compute_texture_aliasing, validate_texture_slots, ShaderTextureSlot, Texture,
    TextureBinding,
};

/// Maximum compute invocations (`x * y * z`) per single `dispatch*` call.
pub const MAX_COMPUTE_INVOCATIONS: u64 = 262_144;

/// Maximum total compute invocations across all dispatches in one frame.
pub const MAX_FRAME_COMPUTE_INVOCATIONS: u64 = 1_048_576;

const FORBIDDEN_ATOMIC_IDENTS: &[&str] = &[
    "atomic",
    "atomicLoad",
    "atomicStore",
    "atomicAdd",
    "atomicSub",
    "atomicMax",
    "atomicMin",
    "atomicAnd",
    "atomicOr",
    "atomicXor",
    "atomicExchange",
    "atomicCompareExchangeWeak",
];

const FORBIDDEN_BARRIER_IDENTS: &[&str] = &[
    "workgroupBarrier",
    "storageBarrier",
    "textureBarrier",
    "workgroupUniformLoad",
];

/// Dimensionality of a [`ComputeShader`] dispatch (selects workgroup size and entry point).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DispatchDims {
    /// 1D dispatch (`@workgroup_size(64, 1, 1)`).
    D1 = 0,
    /// 2D dispatch (`@workgroup_size(8, 8, 1)`).
    D2 = 1,
    /// 3D dispatch (`@workgroup_size(4, 4, 4)`).
    D3 = 2,
}

impl DispatchDims {
    /// Decode from the stable wasm ABI discriminant.
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::D1),
            1 => Some(Self::D2),
            2 => Some(Self::D3),
            _ => None,
        }
    }

    /// Entry point name inside the wrapped `ComputeShader` WGSL module.
    pub(crate) fn entry_point(self) -> &'static str {
        match self {
            Self::D1 => "_hp_cs_1d",
            Self::D2 => "_hp_cs_2d",
            Self::D3 => "_hp_cs_3d",
        }
    }

    /// Compute workgroup counts `(wx, wy, wz)` for the given invocation counts.
    pub(crate) fn workgroup_counts(self, counts: [u32; 3]) -> [u32; 3] {
        match self {
            Self::D1 => [counts[0].div_ceil(64), 1, 1],
            Self::D2 => [counts[0].div_ceil(8), counts[1].div_ceil(8), 1],
            Self::D3 => [
                counts[0].div_ceil(4),
                counts[1].div_ceil(4),
                counts[2].div_ceil(4),
            ],
        }
    }
}

/// One recorded [`ComputeShader`] dispatch handed to the renderer in exact call order.
#[derive(Clone, Debug)]
pub struct ComputeDispatch {
    pub key: ShaderCacheKey,
    pub wgsl: String,
    pub uniform_bytes: Vec<u8>,
    pub buffers: Vec<BufferBinding>,
    pub textures: Vec<TextureBinding>,
    pub dims: DispatchDims,
    pub counts: [u32; 3],
}

#[derive(Clone, Debug)]
pub(crate) struct WrappedComputeWgsl {
    pub code: String,
    pub user_byte_start: usize,
    pub user_byte_end: usize,
    pub postamble_main_calls: [(usize, usize); 3],
}

/// A custom WGSL compute shader executed on the GPU with [`dispatch`](crate::dispatch),
/// [`dispatch_2d`](crate::dispatch_2d), or [`dispatch_3d`](crate::dispatch_3d).
///
/// Write a plain `fn main(id: vec3u)` function (plus any helper functions).
/// Hipparchia supplies `@compute @workgroup_size(...)` (`64` for 1D, `8x8` for
/// 2D, `4x4x4` for 3D) and bounds-checks `id` against the dispatched invocation
/// counts.
///
/// Built-in uniforms `u` (`resolution`, `mouse`, `time`, `frame`,
/// `mouse_pressed`, `progress`, plus custom `.uniform(...)` fields) and the
/// shared WGSL helper library (`hash12`, `simplex3d`, SDFs, math, easing) are
/// available automatically. Atomics, `workgroupBarrier`, and `var<workgroup>`
/// shared memory are not supported.
#[derive(Clone, Debug)]
pub struct ComputeShader {
    id: u64,
    schema_version: u64,
    source: String,
    uniforms: Vec<(String, UniformValue)>,
    buffers: Vec<ShaderBufferSlot>,
    textures: Vec<ShaderTextureSlot>,
    buffer_swap_error: Option<ShaderError>,
    texture_swap_error: Option<ShaderError>,
    validation: Result<WrappedComputeWgsl, ShaderError>,
    empty: bool,
}

impl Default for ComputeShader {
    /// An empty placeholder shader (useful for initializing `#[derive(Default)]`
    /// sketch fields before replacing them in `setup`). Dispatching an empty
    /// default shader is a no-op.
    fn default() -> Self {
        Self {
            id: 0,
            schema_version: 0,
            source: String::new(),
            uniforms: Vec::new(),
            buffers: Vec::new(),
            textures: Vec::new(),
            buffer_swap_error: None,
            texture_swap_error: None,
            validation: Ok(WrappedComputeWgsl {
                code: String::new(),
                user_byte_start: 0,
                user_byte_end: 0,
                postamble_main_calls: [(0, 0); 3],
            }),
            empty: true,
        }
    }
}

impl ComputeShader {
    /// Create a new [`ComputeShader`] from WGSL source defining `fn main(id: vec3u)`.
    ///
    /// Validates the WGSL immediately with `naga` (re-validating as custom
    /// uniforms, buffers, and textures are attached). Never panics on invalid WGSL.
    pub fn new(source: impl Into<String>) -> Self {
        let mut shader = Self {
            id: NEXT_SHADER_ID.fetch_add(1, Ordering::Relaxed),
            schema_version: 1,
            source: source.into(),
            uniforms: Vec::new(),
            buffers: Vec::new(),
            textures: Vec::new(),
            buffer_swap_error: None,
            texture_swap_error: None,
            validation: Err(ShaderError {
                kind: ShaderKind::Compute,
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

    /// Declare a custom uniform (numeric, matrix, or read-only `&Texture`) with
    /// its initial value and return `self` for builder chaining.
    ///
    /// Numeric/matrix uniforms are accessed as `u.<name>`. Passing a `&Texture`
    /// binds it read-only as `<name>: texture_2d<f32>` + `<name>_sampler: sampler`.
    pub fn uniform(mut self, name: impl Into<String>, value: impl Into<UniformValue>) -> Self {
        self.add_uniform(name, value);
        self
    }

    /// Declare (or replace) a custom uniform or read-only texture in place and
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
                self.texture_swap_error = check_compute_texture_aliasing(&self.textures).err();
            } else {
                self.add_texture_with_access(name, &tex, false);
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
    pub fn set(&mut self, name: &str, value: impl Into<UniformValue>) {
        if self.empty {
            return;
        }
        let value = value.into();
        if let UniformValue::Texture(tex) = value {
            self.set_texture(name, &tex);
            return;
        }
        if let Some((_, existing)) = self.uniforms.iter_mut().find(|(n, _)| n == name) {
            if existing.same_kind(value) {
                *existing = value;
            }
        }
    }

    /// Bind a GPU [`Buffer`] read-write (`var<storage, read_write> <name>: array<T>`)
    /// and return `self` for builder chaining.
    pub fn buffer(mut self, name: impl Into<String>, buf: &Buffer) -> Self {
        self.add_buffer(name, buf);
        self
    }

    /// Bind a GPU [`Buffer`] read-write in place and re-validate the WGSL.
    pub fn add_buffer(&mut self, name: impl Into<String>, buf: &Buffer) {
        self.add_buffer_with_access(name, buf, true);
    }

    /// Bind a GPU [`Buffer`] read-only (`var<storage, read> <name>: array<T>`)
    /// and return `self` for builder chaining.
    pub fn buffer_read(mut self, name: impl Into<String>, buf: &Buffer) -> Self {
        self.add_buffer_read(name, buf);
        self
    }

    /// Bind a GPU [`Buffer`] read-only in place and re-validate the WGSL.
    pub fn add_buffer_read(&mut self, name: impl Into<String>, buf: &Buffer) {
        self.add_buffer_with_access(name, buf, false);
    }

    pub(crate) fn add_buffer_with_access(
        &mut self,
        name: impl Into<String>,
        buf: &Buffer,
        writable: bool,
    ) {
        if self.empty {
            return;
        }
        self.buffers.push(ShaderBufferSlot {
            name: name.into(),
            buffer_id: buf.id(),
            elem_kind: buf.elem_kind(),
            writable,
        });
        self.buffer_swap_error = None;
        self.schema_version = self.schema_version.wrapping_add(1);
        self.revalidate();
    }

    /// Swap a previously declared buffer binding to another [`Buffer`] of the
    /// same element type, preserving its read / read-write access mode without
    /// recompiling the pipeline.
    pub fn set_buffer(&mut self, name: &str, buf: &Buffer) {
        if self.empty {
            return;
        }
        let Some(idx) = self.buffers.iter().position(|s| s.name == name) else {
            self.buffer_swap_error = Some(ShaderError {
                kind: ShaderKind::Compute,
                message: format!(
                    "buffer '{name}' was not declared with .buffer() or .buffer_read()"
                ),
                line: None,
                column: None,
                snippet: None,
            });
            return;
        };
        if self.buffers[idx].elem_kind != buf.elem_kind() {
            self.buffer_swap_error = Some(ShaderError {
                kind: ShaderKind::Compute,
                message: format!(
                    "buffer '{name}' expects {}, cannot rebind with {}",
                    self.buffers[idx].elem_kind.display_name(),
                    buf.elem_kind().display_name()
                ),
                line: None,
                column: None,
                snippet: None,
            });
            return;
        }
        self.buffers[idx].buffer_id = buf.id();
        self.buffer_swap_error = check_compute_buffer_aliasing(&self.buffers).err();
    }

    /// Bind a GPU [`Texture`] read-write (exposing `<name>`, `<name>_sampler` for
    /// reading the pre-dispatch snapshot and `<name>_out` for `tex_write`) and
    /// return `self` for builder chaining.
    pub fn texture(mut self, name: impl Into<String>, tex: &Texture) -> Self {
        self.add_texture(name, tex);
        self
    }

    /// Bind a GPU [`Texture`] read-write in place and re-validate the WGSL.
    pub fn add_texture(&mut self, name: impl Into<String>, tex: &Texture) {
        self.add_texture_with_access(name, tex, true);
    }

    /// Bind a GPU [`Texture`] read-only (exposing `<name>` and `<name>_sampler`)
    /// and return `self` for builder chaining.
    pub fn texture_read(mut self, name: impl Into<String>, tex: &Texture) -> Self {
        self.add_texture_read(name, tex);
        self
    }

    /// Bind a GPU [`Texture`] read-only in place and re-validate the WGSL.
    pub fn add_texture_read(&mut self, name: impl Into<String>, tex: &Texture) {
        self.add_texture_with_access(name, tex, false);
    }

    pub(crate) fn add_texture_with_access(
        &mut self,
        name: impl Into<String>,
        tex: &Texture,
        writable: bool,
    ) {
        if self.empty {
            return;
        }
        self.textures.push(ShaderTextureSlot {
            name: name.into(),
            texture_id: tex.id(),
            linear: tex.is_linear(),
            repeat: tex.is_repeat(),
            writable,
        });
        self.texture_swap_error = None;
        self.schema_version = self.schema_version.wrapping_add(1);
        self.revalidate();
    }

    /// Swap a previously declared texture binding to another [`Texture`],
    /// preserving its read-only / read-write access mode without recompiling.
    pub fn set_texture(&mut self, name: &str, tex: &Texture) {
        if self.empty {
            return;
        }
        let Some(idx) = self.textures.iter().position(|s| s.name == name) else {
            self.texture_swap_error = Some(ShaderError {
                kind: ShaderKind::Compute,
                message: format!(
                    "texture '{name}' was not declared with .texture(), .texture_read(), or .uniform()"
                ),
                line: None,
                column: None,
                snippet: None,
            });
            return;
        };
        self.textures[idx].texture_id = tex.id();
        self.textures[idx].linear = tex.is_linear();
        self.textures[idx].repeat = tex.is_repeat();
        self.texture_swap_error = check_compute_texture_aliasing(&self.textures).err();
    }

    /// Re-run validation and return `Ok(())` if valid or the [`ShaderError`].
    pub fn validate(&self) -> Result<(), ShaderError> {
        if let Some(err) = &self.buffer_swap_error {
            return Err(err.clone());
        }
        if let Some(err) = &self.texture_swap_error {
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
            .or(self.texture_swap_error.as_ref())
            .or_else(|| self.validation.as_ref().err())
    }

    /// Whether the shader passed WGSL validation.
    pub fn is_valid(&self) -> bool {
        self.buffer_swap_error.is_none()
            && self.texture_swap_error.is_none()
            && self.validation.is_ok()
    }

    /// Whether this is an empty [`ComputeShader::default`] placeholder.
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

    fn revalidate(&mut self) {
        self.validation =
            wrap_and_validate_compute(&self.source, &self.uniforms, &self.buffers, &self.textures);
    }
}

fn compute_error_at(user_source: &str, byte_offset: usize, message: String) -> ShaderError {
    let (line, col, snippet) = byte_offset_to_line_col(user_source, byte_offset);
    ShaderError {
        kind: ShaderKind::Compute,
        message,
        line: Some(line),
        column: Some(col),
        snippet,
    }
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Scan `user_source` (skipping `//` and nested `/* */` comments) for:
/// - disallowed attributes (`@compute`, `@workgroup_size`, `@vertex`, `@fragment`, `@group`, `@binding`)
/// - top-level `fn <name>` collisions with `BUILTIN_SHADER_LIB_NAMES` or `_hp_`
/// - forbidden features: atomics, `workgroupBarrier` / barriers, and `var<workgroup>` shared memory
fn scan_compute_source(user_source: &str) -> Result<(), ShaderError> {
    let bytes = user_source.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut brace_depth = 0usize;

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
                        "compute" | "workgroup_size" | "vertex" | "fragment" => {
                            return Err(compute_error_at(
                                user_source,
                                at_pos,
                                format!(
                                    "remove '@{attr}' — Hipparchia wraps compute entry points and workgroup sizes automatically"
                                ),
                            ));
                        }
                        "group" | "binding" => {
                            return Err(compute_error_at(
                                user_source,
                                at_pos,
                                format!(
                                    "remove '@{attr}' — Hipparchia manages uniform and buffer bindings automatically"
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
                let ident = &user_source[start..i];

                // Reject atomics anywhere in user code
                if FORBIDDEN_ATOMIC_IDENTS.contains(&ident) {
                    return Err(compute_error_at(
                        user_source,
                        start,
                        format!(
                            "'{ident}' is not supported in ComputeShader (atomics are not allowed)"
                        ),
                    ));
                }
                // Reject workgroup/storage/texture barriers anywhere in user code
                if FORBIDDEN_BARRIER_IDENTS.contains(&ident) {
                    return Err(compute_error_at(
                        user_source,
                        start,
                        format!(
                            "'{ident}' is not supported in ComputeShader (workgroup barriers and shared memory are not allowed)"
                        ),
                    ));
                }
                // Reject `var<workgroup>` shared memory declarations
                if ident == "var" {
                    let after_var = skip_ws_and_comments(bytes, i);
                    if after_var < len && bytes[after_var] == b'<' {
                        let space_start = skip_ws_and_comments(bytes, after_var + 1);
                        if space_start < len && is_ident_start(bytes[space_start]) {
                            let mut space_end = space_start + 1;
                            while space_end < len && is_ident_cont(bytes[space_end]) {
                                space_end += 1;
                            }
                            if &user_source[space_start..space_end] == "workgroup" {
                                return Err(compute_error_at(
                                    user_source,
                                    start,
                                    "shared workgroup memory ('var<workgroup>') is not supported in ComputeShader"
                                        .to_string(),
                                ));
                            }
                        }
                    }
                }

                if brace_depth == 0 {
                    if ident == "fn" {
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
                                return Err(compute_error_at(
                                    user_source,
                                    name_start,
                                    format!(
                                        "function '{builtin}' collides with a built-in helper of the same name"
                                    ),
                                ));
                            }
                            if name.starts_with("_hp_") {
                                return Err(compute_error_at(
                                    user_source,
                                    name_start,
                                    format!(
                                        "function '{name}' uses reserved internal prefix '_hp_'"
                                    ),
                                ));
                            }
                            i = name_end;
                        }
                    } else if ident == "struct" {
                        let name_start = skip_ws_and_comments(bytes, i);
                        if name_start < len && is_ident_start(bytes[name_start]) {
                            let mut name_end = name_start + 1;
                            while name_end < len && is_ident_cont(bytes[name_end]) {
                                name_end += 1;
                            }
                            let name = &user_source[name_start..name_end];
                            if name.starts_with("_hp_") {
                                return Err(compute_error_at(
                                    user_source,
                                    name_start,
                                    format!("struct '{name}' uses reserved internal prefix '_hp_'"),
                                ));
                            }
                            i = name_end;
                        }
                    }
                }
            }
            _ => {
                i += 1;
            }
        }
    }

    Ok(())
}

/// Secondary AST check on the parsed `naga::Module` to ensure no workgroup memory,
/// atomics, or barriers slip past source scanning.
fn check_naga_compute_restrictions(
    module: &naga::Module,
    user_source: &str,
    wrapped: &WrappedComputeWgsl,
) -> Result<(), ShaderError> {
    for (_, gv) in module.global_variables.iter() {
        if gv.space == naga::AddressSpace::WorkGroup {
            return Err(ShaderError {
                kind: ShaderKind::Compute,
                message:
                    "shared workgroup memory ('var<workgroup>') is not supported in ComputeShader"
                        .to_string(),
                line: None,
                column: None,
                snippet: None,
            });
        }
    }
    for (_, ty) in module.types.iter() {
        if matches!(ty.inner, naga::TypeInner::Atomic(_)) {
            return Err(ShaderError {
                kind: ShaderKind::Compute,
                message: "atomics are not supported in ComputeShader".to_string(),
                line: None,
                column: None,
                snippet: None,
            });
        }
    }
    fn check_block(
        block: &naga::Block,
        user_source: &str,
        wrapped: &WrappedComputeWgsl,
    ) -> Result<(), ShaderError> {
        for (stmt, span) in block.span_iter() {
            let pos = span.to_range().map(|r| r.start);
            match stmt {
                naga::Statement::Barrier(_) => {
                    return Err(map_compute_span_to_error(
                        user_source,
                        wrapped,
                        pos,
                        "workgroupBarrier / barriers are not supported in ComputeShader"
                            .to_string(),
                    ));
                }
                naga::Statement::Atomic { .. } => {
                    return Err(map_compute_span_to_error(
                        user_source,
                        wrapped,
                        pos,
                        "atomics are not supported in ComputeShader".to_string(),
                    ));
                }
                naga::Statement::WorkGroupUniformLoad { .. } => {
                    return Err(map_compute_span_to_error(
                        user_source,
                        wrapped,
                        pos,
                        "shared workgroup memory is not supported in ComputeShader".to_string(),
                    ));
                }
                naga::Statement::Block(b) => check_block(b, user_source, wrapped)?,
                naga::Statement::If { accept, reject, .. } => {
                    check_block(accept, user_source, wrapped)?;
                    check_block(reject, user_source, wrapped)?;
                }
                naga::Statement::Switch { cases, .. } => {
                    for case in cases {
                        check_block(&case.body, user_source, wrapped)?;
                    }
                }
                naga::Statement::Loop {
                    body, continuing, ..
                } => {
                    check_block(body, user_source, wrapped)?;
                    check_block(continuing, user_source, wrapped)?;
                }
                _ => {}
            }
        }
        Ok(())
    }
    for (_, func) in module.functions.iter() {
        check_block(&func.body, user_source, wrapped)?;
    }
    Ok(())
}

/// Build the wrapped WGSL program for a [`ComputeShader`], recording exact byte
/// offsets for user-relative error mapping.
pub(crate) fn wrap_compute_wgsl(
    user_source: &str,
    uniforms: &[(String, UniformValue)],
    buffers: &[ShaderBufferSlot],
    textures: &[ShaderTextureSlot],
) -> WrappedComputeWgsl {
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
    code.push_str("@group(0) @binding(0) var<uniform> u: _HpUniforms;\n");
    code.push_str("@group(0) @binding(1) var<uniform> _hp_dispatch: vec4u;\n");
    let mut next_binding = 0usize;
    for buf in buffers {
        let access = if buf.writable { "read_write" } else { "read" };
        code.push_str(&format!(
            "@group(1) @binding({next_binding}) var<storage, {access}> {}: array<{}>;\n",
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
        if tex.writable {
            let ob = next_binding;
            next_binding += 1;
            code.push_str(&format!(
                "@group(1) @binding({ob}) var {}_out: texture_storage_2d<rgba8unorm, write>;\n",
                tex.name
            ));
        }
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

    // --- POSTAMBLE (3 entry points: 1D 64, 2D 8x8, 3D 4x4x4) ---
    code.push_str("@compute @workgroup_size(64, 1, 1)\n");
    code.push_str("fn _hp_cs_1d(@builtin(global_invocation_id) _hp_id: vec3u) {\n");
    code.push_str("    if (_hp_id.x >= _hp_dispatch.x) { return; }\n");
    let call0_start = code.len();
    code.push_str("    main(_hp_id);\n");
    let call0_end = code.len();
    code.push_str("}\n\n");

    code.push_str("@compute @workgroup_size(8, 8, 1)\n");
    code.push_str("fn _hp_cs_2d(@builtin(global_invocation_id) _hp_id: vec3u) {\n");
    code.push_str(
        "    if (_hp_id.x >= _hp_dispatch.x || _hp_id.y >= _hp_dispatch.y) { return; }\n",
    );
    let call1_start = code.len();
    code.push_str("    main(_hp_id);\n");
    let call1_end = code.len();
    code.push_str("}\n\n");

    code.push_str("@compute @workgroup_size(4, 4, 4)\n");
    code.push_str("fn _hp_cs_3d(@builtin(global_invocation_id) _hp_id: vec3u) {\n");
    code.push_str("    if (_hp_id.x >= _hp_dispatch.x || _hp_id.y >= _hp_dispatch.y || _hp_id.z >= _hp_dispatch.z) { return; }\n");
    let call2_start = code.len();
    code.push_str("    main(_hp_id);\n");
    let call2_end = code.len();
    code.push_str("}\n\n");

    // Per-texture write helpers for read-write bound textures (using global
    // `<name>_out` directly so naga's storage-texture global-variable check passes).
    for tex in textures {
        if tex.writable {
            code.push_str(&format!(
                "fn write_{name}(coord: vec2u, gray: f32, highlighted: bool) {{\n\
                 \x20   let dims = textureDimensions({name}_out);\n\
                 \x20   if (coord.x >= dims.x || coord.y >= dims.y) {{ return; }}\n\
                 \x20   textureStore({name}_out, vec2i(coord), tex_pixel(gray, highlighted));\n\
                 }}\n\n",
                name = tex.name
            ));
        }
    }

    code.push_str(SHADER_LIB_WGSL);

    WrappedComputeWgsl {
        code,
        user_byte_start,
        user_byte_end,
        postamble_main_calls: [
            (call0_start, call0_end),
            (call1_start, call1_end),
            (call2_start, call2_end),
        ],
    }
}

fn map_compute_span_to_error(
    user_source: &str,
    wrapped: &WrappedComputeWgsl,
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
                kind: ShaderKind::Compute,
                message,
                line: Some(line),
                column: Some(col),
                snippet,
            };
        }
        if wrapped
            .postamble_main_calls
            .iter()
            .any(|&(s, e)| pos >= s && pos <= e)
        {
            let msg = if raw_message.contains("main")
                && (raw_message.contains("no definition") || raw_message.contains("not found"))
            {
                "missing required function 'fn main(id: vec3u)'".to_string()
            } else {
                format!("expected 'fn main(id: vec3u)' ({raw_message})")
            };
            return ShaderError {
                kind: ShaderKind::Compute,
                message: msg,
                line: None,
                column: None,
                snippet: None,
            };
        }
    }
    ShaderError {
        kind: ShaderKind::Compute,
        message: raw_message,
        line: None,
        column: None,
        snippet: None,
    }
}

/// Validate [`ComputeShader`] WGSL source with custom uniforms and bound
/// buffer declarations `(name, elem_kind, writable)`.
pub fn validate_compute_wgsl(
    user_source: &str,
    uniforms: &[(String, UniformValue)],
    buffers: &[(String, BufferElementKind, bool)],
) -> Result<(), ShaderError> {
    validate_compute_wgsl_with_textures(user_source, uniforms, buffers, &[])
}

/// Validate [`ComputeShader`] WGSL source with custom uniforms, bound buffer
/// declarations `(name, elem_kind, writable)`, and bound texture declarations
/// `(name, writable)` (for `.texture(name, &tex)` / `.texture_read(name, &tex)`).
pub fn validate_compute_wgsl_with_textures(
    user_source: &str,
    uniforms: &[(String, UniformValue)],
    buffers: &[(String, BufferElementKind, bool)],
    extra_textures: &[(String, bool)],
) -> Result<(), ShaderError> {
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
    for (name, writable) in extra_textures {
        if !textures.iter().any(|t| t.name == *name) {
            textures.push(ShaderTextureSlot {
                name: name.clone(),
                texture_id: 0,
                linear: false,
                repeat: false,
                writable: *writable,
            });
        }
    }
    let slots: Vec<ShaderBufferSlot> = buffers
        .iter()
        .map(|(name, elem_kind, writable)| ShaderBufferSlot {
            name: name.clone(),
            buffer_id: 0,
            elem_kind: *elem_kind,
            writable: *writable,
        })
        .collect();
    wrap_and_validate_compute(user_source, &scalar_uniforms, &slots, &textures).map(|_| ())
}

pub(crate) fn wrap_and_validate_compute(
    user_source: &str,
    uniforms: &[(String, UniformValue)],
    buffers: &[ShaderBufferSlot],
    textures: &[ShaderTextureSlot],
) -> Result<WrappedComputeWgsl, ShaderError> {
    validate_source_length(user_source, ShaderKind::Compute)?;
    validate_uniforms(uniforms, ShaderKind::Compute)?;
    validate_buffer_slots(buffers, ShaderKind::Compute)?;
    validate_texture_slots(textures, buffers, ShaderKind::Compute)?;
    scan_compute_source(user_source)?;

    let wrapped = wrap_compute_wgsl(user_source, uniforms, buffers, textures);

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
            return Err(map_compute_span_to_error(
                user_source,
                &wrapped,
                best_pos,
                full_msg,
            ));
        }
    };

    check_naga_compute_restrictions(&module, user_source, &wrapped)?;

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
        return Err(map_compute_span_to_error(
            user_source,
            &wrapped,
            best_pos,
            format_validation_error(err.as_inner()),
        ));
    }

    Ok(wrapped)
}

impl Context {
    /// Dispatch a [`ComputeShader`] with `dims` and invocation `counts`.
    /// Enforces per-dispatch and per-frame safety caps (logging once and skipping
    /// when exceeded). Valid in both `setup()` and `draw()`.
    pub fn dispatch_compute(
        &mut self,
        shader: &ComputeShader,
        dims: DispatchDims,
        counts: [u32; 3],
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

        if counts[0] == 0 || counts[1] == 0 || counts[2] == 0 {
            return;
        }

        if let Err(err) = check_compute_buffer_aliasing(&shader.buffers) {
            self.report_limit_once(ShaderLimitKind::BufferAliasing, key, err.to_string());
            return;
        }
        if let Err(err) = check_compute_texture_aliasing(&shader.textures) {
            self.report_limit_once(ShaderLimitKind::TextureAliasing, key, err.to_string());
            return;
        }

        // Resolve bound storage buffers
        let mut resolved_buffers = Vec::with_capacity(shader.buffers.len());
        for slot in &shader.buffers {
            let Some(idx) = slot.buffer_id.checked_sub(1).map(|i| i as usize) else {
                self.report_limit_once(
                    ShaderLimitKind::BufferUnbound,
                    key,
                    format!(
                        "compute shader skipped: buffer '{}' is empty or uninitialized",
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
                        "compute shader skipped: buffer '{}' does not exist on this context",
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
                        "compute shader skipped: buffer '{}' element type mismatch",
                        slot.name
                    ),
                );
                return;
            }
            resolved_buffers.push(BufferBinding {
                buffer_idx: idx,
                writable: slot.writable,
                visibility: BufferStageVisibility::COMPUTE,
            });
        }

        // Resolve bound textures
        let mut resolved_textures = Vec::with_capacity(shader.textures.len());
        for slot in &shader.textures {
            let Some(idx) = slot.texture_id.checked_sub(1).map(|i| i as usize) else {
                self.report_limit_once(
                    ShaderLimitKind::TextureUnbound,
                    key,
                    format!(
                        "compute shader skipped: texture '{}' is empty or uninitialized",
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
                        "compute shader skipped: texture '{}' does not exist on this context",
                        slot.name
                    ),
                );
                return;
            }
            resolved_textures.push(TextureBinding {
                texture_idx: idx,
                linear: slot.linear,
                repeat: slot.repeat,
                writable: slot.writable,
                visibility: BufferStageVisibility::COMPUTE,
            });
        }

        let total_items = u64::from(counts[0])
            .saturating_mul(u64::from(counts[1]))
            .saturating_mul(u64::from(counts[2]));
        if total_items > MAX_COMPUTE_INVOCATIONS {
            self.report_limit_once(
                ShaderLimitKind::ComputeInvocations,
                key,
                format!(
                    "compute shader limit exceeded: {total_items} invocations exceeds maximum {MAX_COMPUTE_INVOCATIONS} per dispatch; skipping dispatch"
                ),
            );
            return;
        }
        if self.frame_gpu_passes >= MAX_GPU_PASSES_PER_FRAME {
            self.report_limit_once(
                ShaderLimitKind::FrameGpuPasses,
                key,
                format!(
                    "shader limit exceeded: maximum {MAX_GPU_PASSES_PER_FRAME} GPU shader passes per frame; skipping dispatch"
                ),
            );
            return;
        }
        if self.frame_compute_invocations.saturating_add(total_items)
            > MAX_FRAME_COMPUTE_INVOCATIONS
        {
            self.report_limit_once(
                ShaderLimitKind::FrameComputeInvocations,
                key,
                format!(
                    "compute shader limit exceeded: total compute invocations per frame exceeds maximum {MAX_FRAME_COMPUTE_INVOCATIONS}; skipping dispatch"
                ),
            );
            return;
        }

        self.frame_gpu_passes += 1;
        self.frame_compute_invocations += total_items;

        let builtins = self.capture_builtin_uniforms();
        let uniform_bytes = shader.pack_uniforms(builtins);

        self.flush_geometry_step();
        self.render_steps
            .push(PendingRenderStep::Compute(ComputeDispatch {
                key,
                wgsl,
                uniform_bytes,
                buffers: resolved_buffers,
                textures: resolved_textures,
                dims,
                counts,
            }));
    }

    /// Run `shader` for 1D invocations `id.x in 0..count` (`id.y = 0, id.z = 0`).
    pub fn dispatch(&mut self, shader: &ComputeShader, count: u32) {
        self.dispatch_compute(shader, DispatchDims::D1, [count, 1, 1]);
    }

    /// Run `shader` for 2D invocations `id.x in 0..w`, `id.y in 0..h` (`id.z = 0`).
    pub fn dispatch_2d(&mut self, shader: &ComputeShader, w: u32, h: u32) {
        self.dispatch_compute(shader, DispatchDims::D2, [w, h, 1]);
    }

    /// Run `shader` for 3D invocations `id.x in 0..x`, `id.y in 0..y`, `id.z in 0..z`.
    pub fn dispatch_3d(&mut self, shader: &ComputeShader, x: u32, y: u32, z: u32) {
        self.dispatch_compute(shader, DispatchDims::D3, [x, y, z]);
    }

    /// Host-side helper for wasm guests (`hp_compute_shader_new`).
    pub fn compute_shader_new(&mut self, source: &str) -> u32 {
        let shader = ComputeShader::new(source);
        self.host_compute_shaders.push(shader);
        self.host_compute_shaders.len() as u32
    }

    /// Host-side helper for wasm guests (`hp_compute_shader_uniform_bytes`).
    pub fn compute_shader_uniform(&mut self, id: u32, name: &str, value: UniformValue) {
        if let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_compute_shaders.get_mut(idx as usize))
        {
            shader.add_uniform(name, value);
        }
    }

    /// Host-side helper for wasm guests (`hp_compute_shader_set_bytes`).
    pub fn compute_shader_set(&mut self, id: u32, name: &str, value: UniformValue) {
        if let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_compute_shaders.get_mut(idx as usize))
        {
            shader.set(name, value);
        }
    }

    /// Host-side helper for wasm guests (`hp_compute_shader_buffer`).
    pub fn compute_shader_buffer(&mut self, id: u32, name: &str, buf_id: u32, writable: bool) {
        let buf = self.host_buffer_handle(buf_id).unwrap_or_default();
        if let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_compute_shaders.get_mut(idx as usize))
        {
            shader.add_buffer_with_access(name, &buf, writable);
        }
    }

    /// Host-side helper for wasm guests (`hp_compute_shader_set_buffer`).
    pub fn compute_shader_set_buffer(&mut self, id: u32, name: &str, buf_id: u32) {
        let buf = self.host_buffer_handle(buf_id).unwrap_or_default();
        if let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_compute_shaders.get_mut(idx as usize))
        {
            shader.set_buffer(name, &buf);
        }
    }

    /// Host-side helper for wasm guests (`hp_compute_shader_texture`).
    pub fn compute_shader_texture(
        &mut self,
        id: u32,
        name: &str,
        tex_id: u32,
        linear: bool,
        repeat: bool,
        writable: bool,
    ) {
        let (w, h) = self.texture_dims(tex_id);
        let tex = Texture::from_parts(tex_id, w, h, linear, repeat);
        if let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_compute_shaders.get_mut(idx as usize))
        {
            shader.add_texture_with_access(name, &tex, writable);
        }
    }

    /// Host-side helper for wasm guests (`hp_compute_shader_set_texture`).
    pub fn compute_shader_set_texture(
        &mut self,
        id: u32,
        name: &str,
        tex_id: u32,
        linear: bool,
        repeat: bool,
    ) {
        let (w, h) = self.texture_dims(tex_id);
        let tex = Texture::from_parts(tex_id, w, h, linear, repeat);
        if let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_compute_shaders.get_mut(idx as usize))
        {
            shader.set_texture(name, &tex);
        }
    }

    /// Host-side helper for wasm guests (`hp_dispatch_compute`).
    pub fn dispatch_compute_id(&mut self, id: u32, dims: DispatchDims, counts: [u32; 3]) {
        let Some(shader) = id
            .checked_sub(1)
            .and_then(|idx| self.host_compute_shaders.get(idx as usize))
            .cloned()
        else {
            return;
        };
        self.dispatch_compute(&shader, dims, counts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::with_context;
    use crate::buffer::{
        MAX_BUFFERS_PER_CONTEXT, MAX_BUFFERS_PER_SHADER, MAX_BUFFER_BYTES, MAX_TOTAL_BUFFER_BYTES,
    };
    use crate::renderer::{
        render_frame_to_rgba, render_frame_to_rgba_cpu, with_test_device, RenderStep, Renderer,
    };
    use crate::shader::{MAX_CUSTOM_UNIFORMS, MAX_WGSL_SOURCE_BYTES};
    use crate::values::{Float, Float2, Float3, Float4, Matrix2, Matrix3, Matrix4};
    use crate::{PixelShader, RenderShader};

    const VALID_COMPUTE: &str = r#"
fn main(id: vec3u) {
    let r = hash12(f32(id.x) + u.time);
    particles[id.x] = vec4f(r * u.resolution, 0.0, 1.0);
}
"#;

    #[test]
    fn compute_wrapper_validates_helpers_uniforms_and_buffers() {
        let mut ctx = Context::new(64, 64);
        let (buf_rw, buf_ro) = with_context(&mut ctx, || {
            (
                Buffer::new::<Float4>(16),
                Buffer::from_slice(&[Float::new(1.0); 16]),
            )
        });
        let cs = ComputeShader::new(
            r#"
            fn main(id: vec3u) {
                let s = weights[id.x] + u.gain;
                let v = u.mat3 * vec3f(u.v3.x, u.v3.y, u.v3.z);
                let p = u.mat4 * vec4f(v, 1.0);
                let r = u.mat2 * hash12(f32(id.x));
                particles[id.x] = vec4f(r * s, p.x, p.y);
            }
            "#,
        )
        .uniform("gain", Float::new(1.0))
        .uniform("v3", Float3::new(1.0, 2.0, 3.0))
        .uniform("mat2", Matrix2::identity())
        .uniform("mat3", Matrix3::identity())
        .uniform("mat4", Matrix4::identity())
        .buffer("particles", &buf_rw)
        .buffer_read("weights", &buf_ro);
        assert!(cs.is_valid(), "unexpected error: {:?}", cs.error());
    }

    #[test]
    fn compute_rejects_atomics_barriers_and_workgroup_memory() {
        let atomic_ty = ComputeShader::new(
            "var<storage, read_write> x: array<atomic<u32>>;\nfn main(id: vec3u) {}\n",
        );
        let err = atomic_ty.error().expect("expected atomic rejection");
        assert!(err.message.to_lowercase().contains("atomic"), "got: {err}");
        assert_eq!(err.line, Some(1));

        let atomic_fn = ComputeShader::new("fn main(id: vec3u) {\n    atomicAdd(&x, 1u);\n}\n");
        let err = atomic_fn.error().expect("expected atomicAdd rejection");
        assert!(err.message.to_lowercase().contains("atomic"), "got: {err}");
        assert_eq!(err.line, Some(2));

        let barrier = ComputeShader::new("fn main(id: vec3u) {\n    workgroupBarrier();\n}\n");
        let err = barrier.error().expect("expected barrier rejection");
        assert!(
            err.message.contains("workgroupBarrier") || err.message.contains("barrier"),
            "got: {err}"
        );
        assert_eq!(err.line, Some(2));

        let shared = ComputeShader::new(
            "var<workgroup> tile: array<f32, 64>;\nfn main(id: vec3u) {\n    tile[0] = 1.0;\n}\n",
        );
        let err = shared.error().expect("expected workgroup memory rejection");
        assert!(err.message.contains("workgroup"), "got: {err}");
        assert_eq!(err.line, Some(1));

        // Mentions inside comments must NOT trigger false positives
        let commented = ComputeShader::new(
            "// Do not use atomicAdd or workgroupBarrier or var<workgroup> here\nfn main(id: vec3u) {\n    /* workgroupBarrier() */\n}\n",
        );
        assert!(commented.is_valid(), "got: {:?}", commented.error());
    }

    #[test]
    fn compute_rejects_attributes_missing_main_canvas_and_helper_collisions() {
        let attr = ComputeShader::new("@compute @workgroup_size(64)\nfn main(id: vec3u) {}\n");
        let err = attr.error().expect("expected @compute error");
        assert_eq!(err.line, Some(1));
        assert!(err.message.contains("@compute"), "got: {err}");

        let missing = ComputeShader::new("fn helper(x: f32) -> f32 { return x; }\n");
        let err = missing.error().expect("expected missing main error");
        assert!(err.message.contains("fn main(id: vec3u)"), "got: {err}");

        let canvas =
            ComputeShader::new("fn main(id: vec3u) {\n    let c = canvas(vec2f(0.5));\n}\n");
        let err = canvas.error().expect("expected canvas error");
        assert_eq!(err.line, Some(2));
        assert!(err.message.contains("PixelShader"), "got: {err}");

        let collide = ComputeShader::new(
            "fn hash12(x: f32) -> vec2f { return vec2f(x); }\nfn main(id: vec3u) {}\n",
        );
        let err = collide.error().expect("expected helper collision");
        assert_eq!(err.line, Some(1));
        assert!(err.message.contains("hash12"), "got: {err}");
    }

    #[test]
    fn buffer_name_rules_and_limits_enforced() {
        let mut ctx = Context::new(32, 32);
        let bufs: Vec<Buffer> = with_context(&mut ctx, || {
            (0..5).map(|_| Buffer::new::<Float4>(4)).collect()
        });

        let bad_names = [
            "",
            "1bad",
            "a-b",
            "_",
            "_hp_secret",
            "u",
            "Vertex",
            "Varyings",
            "vertex",
            "fragment",
            "main",
            "shade",
            "hash12",
            "canvas",
        ];
        for bad in bad_names {
            let cs = ComputeShader::new("fn main(id: vec3u) {}").buffer(bad, &bufs[0]);
            assert!(
                !cs.is_valid(),
                "expected buffer name '{bad}' to be rejected"
            );
        }

        // Duplicate buffer name on the same shader
        let dup_name = ComputeShader::new("fn main(id: vec3u) {}")
            .buffer("pts", &bufs[0])
            .buffer("pts", &bufs[1]);
        assert!(
            dup_name
                .error()
                .expect("expected duplicate name error")
                .message
                .contains("duplicate"),
            "got: {:?}",
            dup_name.error()
        );

        // Max 4 buffers per shader
        let too_many = ComputeShader::new("fn main(id: vec3u) {}")
            .buffer("b0", &bufs[0])
            .buffer("b1", &bufs[1])
            .buffer("b2", &bufs[2])
            .buffer("b3", &bufs[3])
            .buffer("b4", &bufs[4]);
        assert!(
            too_many
                .error()
                .expect("expected max buffers error")
                .message
                .contains(&MAX_BUFFERS_PER_SHADER.to_string()),
            "got: {:?}",
            too_many.error()
        );

        // Same buffer bound twice read-write in one ComputeShader -> rejected
        let aliased = ComputeShader::new("fn main(id: vec3u) {}")
            .buffer("a", &bufs[0])
            .buffer("b", &bufs[0]);
        assert!(
            !aliased.is_valid(),
            "same buffer bound twice read-write must fail"
        );

        // Same buffer bound twice read-only in one ComputeShader -> allowed
        let read_twice = ComputeShader::new("fn main(id: vec3u) {}")
            .buffer_read("a", &bufs[0])
            .buffer_read("b", &bufs[0]);
        assert!(read_twice.is_valid(), "got: {:?}", read_twice.error());

        // set_buffer with wrong element type -> error; matching type -> valid again
        let f2_buf = with_context(&mut ctx, || Buffer::new::<Float2>(4));
        let mut swap = ComputeShader::new(VALID_COMPUTE).buffer("particles", &bufs[0]);
        assert!(swap.is_valid());
        swap.set_buffer("particles", &f2_buf);
        assert!(
            swap.error()
                .expect("expected element type mismatch")
                .message
                .contains("Float4"),
            "got: {:?}",
            swap.error()
        );
        swap.set_buffer("particles", &bufs[1]);
        assert!(swap.is_valid());

        // WGSL source > 64 KiB rejected
        let huge = format!(
            "fn main(id: vec3u) {{}}\n// {}",
            "a".repeat(MAX_WGSL_SOURCE_BYTES + 1)
        );
        assert!(ComputeShader::new(huge).error().is_some());

        // > 64 custom uniforms rejected
        let mut many_u = ComputeShader::new("fn main(id: vec3u) {}");
        for i in 0..=MAX_CUSTOM_UNIFORMS {
            many_u.add_uniform(format!("u{i}"), 1.0f32);
        }
        assert!(many_u.error().is_some());
    }

    #[test]
    fn command_recording_order_preserves_setup_dispatch_writes_and_draws() {
        let mut ctx = Context::new(32, 32);
        let (buf, init, step, render, post) = with_context(&mut ctx, || {
            let buf = Buffer::new::<Float4>(4);
            let init = ComputeShader::new(VALID_COMPUTE).buffer("particles", &buf);
            let step = ComputeShader::new(VALID_COMPUTE).buffer("particles", &buf);
            let render = RenderShader::new(
                "fn vertex(i: u32, inst: u32) -> Vertex { return Vertex(particles[inst].xy); }\nfn fragment() -> vec4f { return vec4f(1.0); }\n",
            )
            .buffer("particles", &buf);
            let post = PixelShader::new("fn shade(uv: vec2f, c: vec4f) -> vec4f { return c; }");

            // setup(): dispatch init
            crate::dispatch(&init, 4);
            // frame 1 draw(): background -> write -> dispatch -> draw_points -> draw_shader
            crate::background(10);
            buf.write(&[Float4::new(1.0, 2.0, 0.0, 0.0)]);
            crate::dispatch(&step, 4);
            crate::draw_points_instanced(&render, 1, 4);
            crate::draw_shader(&post);
            (buf, init, step, render, post)
        });
        let _ = (buf, init, step, render, post);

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
                "Compute",
                "Clear",
                "BufferWrite",
                "Compute",
                "Render",
                "Shader"
            ]
        );
    }

    #[test]
    fn buffer_and_compute_limits_log_once_and_skip() {
        let mut ctx = Context::new(32, 32);
        ctx.enable_log_capture();

        with_context(&mut ctx, || {
            // Zero-length new & from_slice: empty buffer, log once
            let z1 = Buffer::new::<Float4>(0);
            let z2 = Buffer::from_slice::<Float4>(&[]);
            assert!(z1.is_empty());
            assert!(z2.is_empty());

            // Over 4 MiB single buffer: empty, log once
            let huge_count = (MAX_BUFFER_BYTES / 16) as u32 + 1;
            let big1 = Buffer::new::<Float4>(huge_count);
            let big2 = Buffer::new::<Float4>(huge_count);
            assert!(big1.is_empty());
            assert!(big2.is_empty());

            // Wrong element type write & too-long write: log once each, skip
            let b = Buffer::new::<Float4>(2);
            b.write(&[Float2::new(1.0, 2.0)]);
            b.write(&[Float2::new(3.0, 4.0)]);
            b.write(&[Float4::default(); 3]);
            b.write(&[Float4::default(); 3]);

            // Over-limit compute invocations (262,144): log once, skip
            let cs = ComputeShader::new(VALID_COMPUTE).buffer("particles", &b);
            crate::dispatch(&cs, (MAX_COMPUTE_INVOCATIONS as u32) + 1);
            crate::dispatch(&cs, (MAX_COMPUTE_INVOCATIONS as u32) + 1);

            // Over-limit GPU passes per frame (64): log once, skip extras
            for _ in 0..70 {
                crate::dispatch(&cs, 1);
            }
        });

        let frame = ctx.take_frame_commands();
        let compute_steps = frame
            .steps
            .iter()
            .filter(|s| matches!(s, RenderStep::Compute(_)))
            .count();
        assert_eq!(compute_steps, MAX_GPU_PASSES_PER_FRAME as usize);
        let write_steps = frame
            .steps
            .iter()
            .filter(|s| matches!(s, RenderStep::BufferWrite { .. }))
            .count();
        assert_eq!(write_steps, 0, "invalid writes must be skipped");

        let logs = ctx.take_logs();
        // Exactly 6 deduplicated limit messages:
        // zero-length, buffer size, write type, write bounds, compute invocations, gpu passes
        assert_eq!(logs.len(), 6, "expected 6 deduplicated logs, got: {logs:?}");

        // Total buffers > 16 MiB cap
        let mut ctx2 = Context::new(32, 32);
        ctx2.enable_log_capture();
        with_context(&mut ctx2, || {
            let chunk = (MAX_BUFFER_BYTES / 16) as u32; // 4 MiB each
            for _ in 0..4 {
                assert!(!Buffer::new::<Float4>(chunk).is_empty());
            }
            assert_eq!(MAX_TOTAL_BUFFER_BYTES, 4 * MAX_BUFFER_BYTES as u64);
            assert!(Buffer::new::<Float4>(1).is_empty());
            assert!(Buffer::new::<Float4>(1).is_empty());
        });
        assert_eq!(ctx2.take_logs().len(), 1);

        // > 32 buffers per sketch cap
        let mut ctx3 = Context::new(32, 32);
        ctx3.enable_log_capture();
        with_context(&mut ctx3, || {
            for _ in 0..MAX_BUFFERS_PER_CONTEXT {
                assert!(!Buffer::new::<Float>(1).is_empty());
            }
            assert!(Buffer::new::<Float>(1).is_empty());
            assert!(Buffer::new::<Float>(1).is_empty());
        });
        assert_eq!(ctx3.take_logs().len(), 1);
    }

    #[test]
    fn cpu_fallback_skips_compute_and_preserves_2d_canvas() {
        let mut ctx = Context::new(16, 16);
        with_context(&mut ctx, || {
            let b = Buffer::new::<Float4>(4);
            let cs = ComputeShader::new(VALID_COMPUTE).buffer("particles", &b);
            crate::background(0);
            crate::no_stroke();
            crate::fill(127);
            crate::rect(2.0, 2.0, 4.0, 4.0);
            b.write(&[Float4::new(1.0, 2.0, 3.0, 4.0)]);
            crate::dispatch(&cs, 4);
        });
        let frame = ctx.take_frame_commands();
        let (rgba, skipped) = render_frame_to_rgba_cpu((16, 16), &frame, ctx.images());
        assert!(
            skipped,
            "CPU fallback must flag skipped_shaders for Compute"
        );
        let inside = (3 * 16 + 3) * 4;
        assert_eq!(&rgba[inside..inside + 4], &[255, 255, 255, 255]);
        assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
    }

    #[test]
    fn gpu_compute_buffer_write_and_render_consistent_in_single_frame() {
        with_test_device(|device, queue| {
            let mut ctx = Context::new(16, 16);
            ctx.set_gpu(device.clone(), queue.clone());
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            let (buf, add_step, render) = with_context(&mut ctx, || {
                // Start with Float4(4.5, 4.5, 0.0, 1.0)
                let buf = Buffer::from_slice(&[Float4::new(4.5, 4.5, 0.0, 1.0)]);
                let add_step = ComputeShader::new(
                    r#"
                    fn main(id: vec3u) {
                        var p = pts[id.x];
                        p.x = p.x + 2.0;
                        pts[id.x] = p;
                    }
                    "#,
                )
                .buffer("pts", &buf);
                let render = RenderShader::new(
                    r#"
                    fn vertex(index: u32, instance: u32) -> Vertex {
                        return Vertex(pts[index].xy);
                    }
                    fn fragment() -> vec4f {
                        return vec4f(1.0, 1.0, 1.0, 1.0);
                    }
                    "#,
                )
                .buffer("pts", &buf);
                assert!(add_step.is_valid(), "{:?}", add_step.error());
                assert!(render.is_valid(), "{:?}", render.error());

                // setup() dispatch moves x from 4.5 -> 6.5
                crate::dispatch(&add_step, 1);
                (buf, add_step, render)
            });

            // Frame 1: draw (x=6.5), then write x=10.5, then dispatch (+2 -> 12.5), then draw (x=12.5)
            with_context(&mut ctx, || {
                crate::background(0);
                crate::draw_points(&render, 1);
                buf.write(&[Float4::new(10.5, 4.5, 0.0, 1.0)]);
                crate::dispatch(&add_step, 1);
                crate::draw_points(&render, 1);
            });
            let frame = ctx.take_frame_commands();
            let rgba = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (16, 16),
                &frame,
                ctx.images(),
                ctx.buffers(),
                ctx.textures(),
            )
            .expect("GPU compute+render failed");

            let px = |x: u32, y: u32| -> [u8; 4] {
                let i = ((y * 16 + x) * 4) as usize;
                [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
            };
            assert_eq!(px(6, 4), [255, 255, 255, 255], "setup dispatch -> x=6.5");
            assert_eq!(
                px(12, 4),
                [255, 255, 255, 255],
                "mid-frame write(10.5) + dispatch(+2) -> x=12.5"
            );
            assert_eq!(
                px(4, 4),
                [0, 0, 0, 255],
                "initial position was advanced before first draw"
            );
            assert_eq!(
                px(10, 4),
                [0, 0, 0, 255],
                "mid-frame write was advanced before second draw"
            );
        });
    }
}
