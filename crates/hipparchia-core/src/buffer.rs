//! Host-owned GPU storage buffers ([`Buffer`]) shared between [`ComputeShader`](crate::ComputeShader)
//! and [`RenderShader`](crate::RenderShader) with zero GPU-to-CPU readback.
//!
//! Buffers are owned lazily by [`Context`] so they are automatically freed on
//! sketch reset/loop/recompile and completely isolated during GIF export.

use wgpu::util::DeviceExt;

use crate::api::with_current_ctx;
use crate::context::{Context, PendingRenderStep};
use crate::shader::{ShaderError, ShaderKind, ShaderLimitKind, BUILTIN_HELPER_NAMES};
use crate::values::{Float, Float2, Float3, Float4, Matrix2, Matrix3, Matrix4};

/// Maximum byte size of a single GPU [`Buffer`] (4 MiB).
pub const MAX_BUFFER_BYTES: usize = 4 * 1024 * 1024;

/// Maximum combined byte size of all GPU [`Buffer`]s on one [`Context`] (16 MiB).
pub const MAX_TOTAL_BUFFER_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum number of GPU [`Buffer`]s allocated on one [`Context`].
pub const MAX_BUFFERS_PER_CONTEXT: usize = 32;

/// Maximum number of GPU [`Buffer`]s bound to a single shader.
pub const MAX_BUFFERS_PER_SHADER: usize = 4;

/// Reserved identifiers that cannot be used as buffer binding names.
const RESERVED_BUFFER_NAMES: &[&str] = &[
    "u",
    "Vertex",
    "Varyings",
    "vertex",
    "fragment",
    "main",
    "shade",
];

/// GPU storage element kind with WGSL storage-buffer layout metadata.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferElementKind {
    /// WGSL `f32` (4-byte stride)
    Float = 0,
    /// WGSL `vec2f` (8-byte stride)
    Float2 = 1,
    /// WGSL `vec3f` (16-byte stride: 12 bytes + 4 bytes padding)
    Float3 = 2,
    /// WGSL `vec4f` (16-byte stride)
    Float4 = 3,
    /// WGSL `mat2x2f` (16-byte stride: 2 × vec2f)
    Matrix2 = 4,
    /// WGSL `mat3x3f` (48-byte stride: 3 × (vec3f + 4 bytes padding))
    Matrix3 = 5,
    /// WGSL `mat4x4f` (64-byte stride: 4 × vec4f)
    Matrix4 = 6,
}

impl BufferElementKind {
    /// Decode from the stable wasm ABI discriminant.
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Float),
            1 => Some(Self::Float2),
            2 => Some(Self::Float3),
            3 => Some(Self::Float4),
            4 => Some(Self::Matrix2),
            5 => Some(Self::Matrix3),
            6 => Some(Self::Matrix4),
            _ => None,
        }
    }

    /// WGSL element type name used in `array<T>`.
    pub fn wgsl_type(self) -> &'static str {
        match self {
            Self::Float => "f32",
            Self::Float2 => "vec2f",
            Self::Float3 => "vec3f",
            Self::Float4 => "vec4f",
            Self::Matrix2 => "mat2x2f",
            Self::Matrix3 => "mat3x3f",
            Self::Matrix4 => "mat4x4f",
        }
    }

    /// Human-readable Hipparchia type name for diagnostics.
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Float => "Float",
            Self::Float2 => "Float2",
            Self::Float3 => "Float3",
            Self::Float4 => "Float4",
            Self::Matrix2 => "Matrix2",
            Self::Matrix3 => "Matrix3",
            Self::Matrix4 => "Matrix4",
        }
    }

    /// Stride in bytes of one element inside a WGSL `array<T>` storage buffer.
    pub fn byte_stride(self) -> usize {
        match self {
            Self::Float => 4,
            Self::Float2 => 8,
            Self::Float3 => 16,
            Self::Float4 => 16,
            Self::Matrix2 => 16,
            Self::Matrix3 => 48,
            Self::Matrix4 => 64,
        }
    }
}

mod private {
    use super::BufferElementKind;

    pub trait BufferElementSealed: Copy {
        const KIND: BufferElementKind;
        fn append_wgsl_bytes(self, out: &mut Vec<u8>);
    }
}

/// Sealed trait for high-level value types that can be stored in a GPU [`Buffer`].
///
/// Implemented for [`Float`], [`Float2`], [`Float3`], [`Float4`], [`Matrix2`],
/// [`Matrix3`], and [`Matrix4`] (and their aliases [`Vec2`](crate::Vec2),
/// [`Vec3`](crate::Vec3), [`Vec4`](crate::Vec4), [`Float2x2`](crate::Float2x2),
/// [`Float3x3`](crate::Float3x3), [`Float4x4`](crate::Float4x4)).
pub trait BufferElement: Copy + private::BufferElementSealed {}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

impl private::BufferElementSealed for Float {
    const KIND: BufferElementKind = BufferElementKind::Float;
    fn append_wgsl_bytes(self, out: &mut Vec<u8>) {
        push_f32(out, self.0);
    }
}
impl BufferElement for Float {}

impl private::BufferElementSealed for Float2 {
    const KIND: BufferElementKind = BufferElementKind::Float2;
    fn append_wgsl_bytes(self, out: &mut Vec<u8>) {
        push_f32(out, self.x);
        push_f32(out, self.y);
    }
}
impl BufferElement for Float2 {}

impl private::BufferElementSealed for Float3 {
    const KIND: BufferElementKind = BufferElementKind::Float3;
    fn append_wgsl_bytes(self, out: &mut Vec<u8>) {
        push_f32(out, self.x);
        push_f32(out, self.y);
        push_f32(out, self.z);
        push_f32(out, 0.0); // WGSL array<vec3f> stride is 16 bytes
    }
}
impl BufferElement for Float3 {}

impl private::BufferElementSealed for Float4 {
    const KIND: BufferElementKind = BufferElementKind::Float4;
    fn append_wgsl_bytes(self, out: &mut Vec<u8>) {
        push_f32(out, self.x);
        push_f32(out, self.y);
        push_f32(out, self.z);
        push_f32(out, self.w);
    }
}
impl BufferElement for Float4 {}

impl private::BufferElementSealed for Matrix2 {
    const KIND: BufferElementKind = BufferElementKind::Matrix2;
    fn append_wgsl_bytes(self, out: &mut Vec<u8>) {
        for col in self.cols {
            push_f32(out, col.x);
            push_f32(out, col.y);
        }
    }
}
impl BufferElement for Matrix2 {}

impl private::BufferElementSealed for Matrix3 {
    const KIND: BufferElementKind = BufferElementKind::Matrix3;
    fn append_wgsl_bytes(self, out: &mut Vec<u8>) {
        for col in self.cols {
            push_f32(out, col.x);
            push_f32(out, col.y);
            push_f32(out, col.z);
            push_f32(out, 0.0); // WGSL mat3x3f columns are 16-byte aligned (48 bytes total)
        }
    }
}
impl BufferElement for Matrix3 {}

impl private::BufferElementSealed for Matrix4 {
    const KIND: BufferElementKind = BufferElementKind::Matrix4;
    fn append_wgsl_bytes(self, out: &mut Vec<u8>) {
        for col in self.cols {
            push_f32(out, col.x);
            push_f32(out, col.y);
            push_f32(out, col.z);
            push_f32(out, col.w);
        }
    }
}
impl BufferElement for Matrix4 {}

pub(crate) fn pack_buffer_slice<T: BufferElement>(data: &[T]) -> Vec<u8> {
    let stride = T::KIND.byte_stride();
    let mut bytes = Vec::with_capacity(data.len().saturating_mul(stride));
    for &item in data {
        item.append_wgsl_bytes(&mut bytes);
    }
    bytes
}

/// Handle to a host-owned GPU storage buffer.
///
/// Created with [`Buffer::new`] or [`Buffer::from_slice`] inside `setup()` or
/// `draw()`, updated with [`Buffer::write`], and bound to
/// [`ComputeShader`](crate::ComputeShader) or [`RenderShader`](crate::RenderShader)
/// via `.buffer(...)` / `.buffer_read(...)` / `.set_buffer(...)`.
#[derive(Clone, Debug)]
pub struct Buffer {
    pub(crate) id: u32,
    pub(crate) len: u32,
    pub(crate) elem_kind: BufferElementKind,
}

impl Default for Buffer {
    /// An empty placeholder buffer (`len() == 0`), useful for `#[derive(Default)]`
    /// sketch structs initialized in `setup()`.
    fn default() -> Self {
        Self {
            id: 0,
            len: 0,
            elem_kind: BufferElementKind::Float,
        }
    }
}

impl Buffer {
    /// Allocate a zero-initialized GPU storage buffer of `count` elements of type `T`.
    ///
    /// Must be called inside `Sketch::setup` or `Sketch::draw`. Returns an empty
    /// buffer and logs once if `count == 0` or a buffer limit is exceeded.
    pub fn new<T: BufferElement>(count: u32) -> Self {
        with_current_ctx(|ctx| ctx.buffer_new(T::KIND, count))
    }

    /// Allocate a GPU storage buffer initialized with the contents of `data`.
    ///
    /// Must be called inside `Sketch::setup` or `Sketch::draw`. Returns an empty
    /// buffer and logs once if `data` is empty or a buffer limit is exceeded.
    pub fn from_slice<T: BufferElement>(data: &[T]) -> Self {
        let stride = T::KIND.byte_stride();
        let Some(byte_len) = data.len().checked_mul(stride) else {
            return with_current_ctx(|ctx| ctx.buffer_from_bytes_oversized(T::KIND, usize::MAX));
        };
        if byte_len > MAX_BUFFER_BYTES {
            return with_current_ctx(|ctx| ctx.buffer_from_bytes_oversized(T::KIND, byte_len));
        }
        let bytes = pack_buffer_slice(data);
        with_current_ctx(|ctx| ctx.buffer_from_bytes(T::KIND, bytes))
    }

    /// Upload `data` into this buffer starting at element 0, ordered with
    /// `dispatch` and `draw_*` calls.
    ///
    /// Logs once and skips if `T` does not match this buffer's element type or
    /// `data.len() > self.len()`.
    pub fn write<T: BufferElement>(&self, data: &[T]) {
        let stride = T::KIND.byte_stride();
        let Some(byte_len) = data.len().checked_mul(stride) else {
            with_current_ctx(|ctx| ctx.buffer_write_oversized(self.id, T::KIND, data.len()));
            return;
        };
        if byte_len > MAX_BUFFER_BYTES {
            with_current_ctx(|ctx| ctx.buffer_write_oversized(self.id, T::KIND, data.len()));
            return;
        }
        let bytes = pack_buffer_slice(data);
        with_current_ctx(|ctx| ctx.buffer_write(self.id, T::KIND, bytes));
    }

    /// Number of elements in this buffer (`0` for [`Buffer::default`] or failed allocations).
    pub fn len(&self) -> u32 {
        self.len
    }

    /// Whether this buffer contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn id(&self) -> u32 {
        self.id
    }

    pub(crate) fn elem_kind(&self) -> BufferElementKind {
        self.elem_kind
    }

    pub(crate) fn from_parts(id: u32, len: u32, elem_kind: BufferElementKind) -> Self {
        Self { id, len, elem_kind }
    }
}

/// Host-side storage buffer owned by [`Context`] and lazily materialized on the GPU.
pub struct HostBuffer {
    pub elem_kind: BufferElementKind,
    pub len: u32,
    pub byte_len: u64,
    /// Initial bytes waiting for first GPU materialization (cleared once uploaded).
    pub pending_init: Option<Vec<u8>>,
    /// Lazily allocated GPU buffer (`STORAGE | COPY_DST`).
    pub gpu: Option<wgpu::Buffer>,
}

/// Stage visibility derived for a storage buffer bound to a shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferStageVisibility {
    pub vertex: bool,
    pub fragment: bool,
    pub compute: bool,
}

impl BufferStageVisibility {
    pub const VERTEX: Self = Self {
        vertex: true,
        fragment: false,
        compute: false,
    };
    pub const FRAGMENT: Self = Self {
        vertex: false,
        fragment: true,
        compute: false,
    };
    pub const VERTEX_FRAGMENT: Self = Self {
        vertex: true,
        fragment: true,
        compute: false,
    };
    pub const COMPUTE: Self = Self {
        vertex: false,
        fragment: false,
        compute: true,
    };
    pub const NONE: Self = Self {
        vertex: false,
        fragment: false,
        compute: false,
    };

    /// Convert to `wgpu::ShaderStages` for bind group layout creation.
    /// Unused bindings fall back to `VERTEX | FRAGMENT` (or `COMPUTE`) so wgpu
    /// never sees an empty stage mask.
    pub fn to_wgpu_render(self) -> wgpu::ShaderStages {
        let mut stages = wgpu::ShaderStages::empty();
        if self.vertex {
            stages |= wgpu::ShaderStages::VERTEX;
        }
        if self.fragment {
            stages |= wgpu::ShaderStages::FRAGMENT;
        }
        if stages.is_empty() {
            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT
        } else {
            stages
        }
    }
}

/// One resolved storage buffer binding handed to the renderer in a draw or compute step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferBinding {
    /// 0-based index into `Context::host_buffers`.
    pub buffer_idx: usize,
    /// `true` for `var<storage, read_write>`, `false` for `var<storage, read>`.
    pub writable: bool,
    /// Derived shader stage visibility.
    pub visibility: BufferStageVisibility,
}

/// Buffer binding declaration stored on [`RenderShader`](crate::RenderShader) and
/// [`ComputeShader`](crate::ComputeShader).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ShaderBufferSlot {
    pub name: String,
    pub buffer_id: u32,
    pub elem_kind: BufferElementKind,
    pub writable: bool,
}

/// Validate a buffer binding name and slot list against all Hipparchia naming
/// and capacity rules.
pub(crate) fn validate_buffer_slots(
    slots: &[ShaderBufferSlot],
    kind: ShaderKind,
) -> Result<(), ShaderError> {
    if slots.len() > MAX_BUFFERS_PER_SHADER {
        return Err(ShaderError {
            kind,
            message: format!(
                "too many buffers bound ({}, maximum is {MAX_BUFFERS_PER_SHADER})",
                slots.len()
            ),
            line: None,
            column: None,
            snippet: None,
        });
    }
    for (i, slot) in slots.iter().enumerate() {
        validate_buffer_name(&slot.name, kind)?;
        if slots[..i].iter().any(|prev| prev.name == slot.name) {
            return Err(ShaderError {
                kind,
                message: format!(
                    "duplicate buffer binding name '{}' on the same shader",
                    slot.name
                ),
                line: None,
                column: None,
                snippet: None,
            });
        }
    }
    if kind == ShaderKind::Compute {
        check_compute_buffer_aliasing(slots)?;
    }
    Ok(())
}

/// Verify that no non-empty GPU buffer is bound twice read-write (or both read
/// and read-write) on the same [`ComputeShader`](crate::ComputeShader).
pub(crate) fn check_compute_buffer_aliasing(
    slots: &[ShaderBufferSlot],
) -> Result<(), ShaderError> {
    for (i, a) in slots.iter().enumerate() {
        if a.buffer_id == 0 {
            continue;
        }
        for b in &slots[i + 1..] {
            if b.buffer_id == a.buffer_id && (a.writable || b.writable) {
                return Err(ShaderError {
                    kind: ShaderKind::Compute,
                    message: format!(
                        "buffer bound to '{}' and '{}' cannot be bound twice when writable (use separate buffers or bind read-only)",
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

/// Validate one buffer binding identifier.
pub(crate) fn validate_buffer_name(name: &str, kind: ShaderKind) -> Result<(), ShaderError> {
    if name.is_empty() {
        return Err(ShaderError {
            kind,
            message: "buffer name cannot be empty".to_string(),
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
            message: format!("buffer name '{name}' is not a valid WGSL identifier"),
            line: None,
            column: None,
            snippet: None,
        });
    }
    if name.starts_with("_hp_") {
        return Err(ShaderError {
            kind,
            message: format!("buffer name '{name}' uses reserved internal prefix '_hp_'"),
            line: None,
            column: None,
            snippet: None,
        });
    }
    if RESERVED_BUFFER_NAMES.contains(&name) {
        return Err(ShaderError {
            kind,
            message: format!("buffer name '{name}' collides with reserved identifier '{name}'"),
            line: None,
            column: None,
            snippet: None,
        });
    }
    if BUILTIN_HELPER_NAMES.contains(&name) {
        return Err(ShaderError {
            kind,
            message: format!(
                "buffer name '{name}' collides with built-in WGSL helper '{name}'"
            ),
            line: None,
            column: None,
            snippet: None,
        });
    }
    Ok(())
}

impl Context {
    pub(crate) fn report_buffer_limit_once(
        &mut self,
        kind: ShaderLimitKind,
        buffer_id: u32,
        msg: String,
    ) {
        if self.reported_buffer_errors.insert((kind, buffer_id)) {
            self.report_diagnostic(msg);
        }
    }

    /// Host-owned storage buffers allocated on this context.
    pub fn buffers(&self) -> &[HostBuffer] {
        &self.host_buffers
    }

    /// Look up a buffer handle from a 1-based host buffer ID (used by wasm hosts).
    pub(crate) fn host_buffer_handle(&self, id: u32) -> Option<Buffer> {
        let idx = id.checked_sub(1)? as usize;
        let hb = self.host_buffers.get(idx)?;
        Some(Buffer::from_parts(id, hb.len, hb.elem_kind))
    }

    /// Allocate a zero-initialized GPU storage buffer on this context.
    pub fn buffer_new(&mut self, elem_kind: BufferElementKind, count: u32) -> Buffer {
        if count == 0 {
            self.report_buffer_limit_once(
                ShaderLimitKind::BufferZeroLength,
                0,
                "buffer limit: cannot create a zero-length Buffer; returning empty buffer"
                    .to_string(),
            );
            return Buffer::from_parts(0, 0, elem_kind);
        }
        let byte_len = (count as u64).saturating_mul(elem_kind.byte_stride() as u64);
        self.allocate_host_buffer(elem_kind, count, byte_len, None)
    }

    /// Allocate a GPU storage buffer initialized from packed WGSL-layout `bytes`.
    pub fn buffer_from_bytes(&mut self, elem_kind: BufferElementKind, bytes: Vec<u8>) -> Buffer {
        let stride = elem_kind.byte_stride();
        if bytes.is_empty() || !bytes.len().is_multiple_of(stride) {
            self.report_buffer_limit_once(
                ShaderLimitKind::BufferZeroLength,
                0,
                "buffer limit: cannot create a zero-length Buffer; returning empty buffer"
                    .to_string(),
            );
            return Buffer::from_parts(0, 0, elem_kind);
        }
        let count = (bytes.len() / stride) as u32;
        let byte_len = bytes.len() as u64;
        self.allocate_host_buffer(elem_kind, count, byte_len, Some(bytes))
    }

    /// Report an oversized buffer creation cleanly (without allocating or trapping).
    pub fn buffer_from_bytes_oversized(
        &mut self,
        elem_kind: BufferElementKind,
        byte_len: usize,
    ) -> Buffer {
        self.report_buffer_limit_once(
            ShaderLimitKind::BufferSize,
            0,
            format!(
                "buffer limit exceeded: requested {byte_len} bytes exceeds maximum {MAX_BUFFER_BYTES} bytes (4 MiB); returning empty buffer"
            ),
        );
        Buffer::from_parts(0, 0, elem_kind)
    }

    fn allocate_host_buffer(
        &mut self,
        elem_kind: BufferElementKind,
        count: u32,
        byte_len: u64,
        pending_init: Option<Vec<u8>>,
    ) -> Buffer {
        if byte_len > MAX_BUFFER_BYTES as u64 {
            self.report_buffer_limit_once(
                ShaderLimitKind::BufferSize,
                0,
                format!(
                    "buffer limit exceeded: requested {byte_len} bytes exceeds maximum {MAX_BUFFER_BYTES} bytes (4 MiB); returning empty buffer"
                ),
            );
            return Buffer::from_parts(0, 0, elem_kind);
        }
        if self.host_buffers.len() >= MAX_BUFFERS_PER_CONTEXT {
            self.report_buffer_limit_once(
                ShaderLimitKind::BufferCount,
                0,
                format!(
                    "buffer limit exceeded: maximum {MAX_BUFFERS_PER_CONTEXT} buffers per sketch; returning empty buffer"
                ),
            );
            return Buffer::from_parts(0, 0, elem_kind);
        }
        if self.total_buffer_bytes.saturating_add(byte_len) > MAX_TOTAL_BUFFER_BYTES {
            self.report_buffer_limit_once(
                ShaderLimitKind::BufferTotalBytes,
                0,
                format!(
                    "buffer limit exceeded: total buffer memory exceeds maximum {MAX_TOTAL_BUFFER_BYTES} bytes (16 MiB); returning empty buffer"
                ),
            );
            return Buffer::from_parts(0, 0, elem_kind);
        }

        self.total_buffer_bytes += byte_len;
        self.host_buffers.push(HostBuffer {
            elem_kind,
            len: count,
            byte_len,
            pending_init,
            gpu: None,
        });
        let id = self.host_buffers.len() as u32;
        Buffer::from_parts(id, count, elem_kind)
    }

    /// Record an ordered write to `id` starting at element 0.
    pub fn buffer_write(&mut self, id: u32, elem_kind: BufferElementKind, bytes: Vec<u8>) {
        if bytes.is_empty() {
            return;
        }
        let Some(idx) = id.checked_sub(1).map(|i| i as usize) else {
            self.report_buffer_limit_once(
                ShaderLimitKind::BufferWriteEmpty,
                0,
                "buffer write skipped: target Buffer is empty".to_string(),
            );
            return;
        };
        let Some(hb) = self.host_buffers.get(idx) else {
            self.report_buffer_limit_once(
                ShaderLimitKind::BufferWriteEmpty,
                id,
                "buffer write skipped: target Buffer does not exist on this context".to_string(),
            );
            return;
        };
        if hb.elem_kind != elem_kind {
            let expected = hb.elem_kind.display_name();
            let got = elem_kind.display_name();
            self.report_buffer_limit_once(
                ShaderLimitKind::BufferWriteType,
                id,
                format!(
                    "buffer write skipped: element type mismatch (buffer stores {expected}, got {got})"
                ),
            );
            return;
        }
        let stride = elem_kind.byte_stride();
        if !bytes.len().is_multiple_of(stride) || (bytes.len() as u64) > hb.byte_len {
            let elem_count = bytes.len() / stride;
            let cap = hb.len;
            self.report_buffer_limit_once(
                ShaderLimitKind::BufferWriteBounds,
                id,
                format!(
                    "buffer write skipped: write of {elem_count} elements exceeds buffer length {cap}"
                ),
            );
            return;
        }

        self.flush_geometry_step();
        self.render_steps.push(PendingRenderStep::BufferWrite {
            buffer_idx: idx,
            bytes,
        });
    }

    /// Report an oversized buffer write cleanly (without allocating or trapping).
    pub fn buffer_write_oversized(
        &mut self,
        id: u32,
        elem_kind: BufferElementKind,
        elem_count: usize,
    ) {
        if let Some(hb) = id
            .checked_sub(1)
            .and_then(|idx| self.host_buffers.get(idx as usize))
        {
            if hb.elem_kind != elem_kind {
                let expected = hb.elem_kind.display_name();
                let got = elem_kind.display_name();
                self.report_buffer_limit_once(
                    ShaderLimitKind::BufferWriteType,
                    id,
                    format!(
                        "buffer write skipped: element type mismatch (buffer stores {expected}, got {got})"
                    ),
                );
                return;
            }
            let cap = hb.len;
            self.report_buffer_limit_once(
                ShaderLimitKind::BufferWriteBounds,
                id,
                format!(
                    "buffer write skipped: write of {elem_count} elements exceeds buffer length {cap}"
                ),
            );
        } else {
            self.report_buffer_limit_once(
                ShaderLimitKind::BufferWriteEmpty,
                id,
                "buffer write skipped: target Buffer is empty".to_string(),
            );
        }
    }

    /// Lazily allocate `wgpu::Buffer` instances for all `HostBuffer`s once a
    /// GPU device has been installed on this context.
    pub(crate) fn materialize_buffers(&mut self) {
        let Some((device, _)) = &self.gpu else {
            return;
        };
        for hb in &mut self.host_buffers {
            if hb.gpu.is_some() || hb.byte_len == 0 {
                continue;
            }
            let buf = if let Some(init_bytes) = hb.pending_init.take() {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("hipparchia-storage-buffer"),
                    contents: &init_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                })
            } else {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("hipparchia-storage-buffer"),
                    size: hb.byte_len,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            hb.gpu = Some(buf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_element_wgsl_byte_layouts_match_spec() {
        assert_eq!(pack_buffer_slice(&[Float::new(1.5)]).len(), 4);
        assert_eq!(pack_buffer_slice(&[Float2::new(1.0, 2.0)]).len(), 8);

        // Float3 occupies 16 bytes (12 bytes + 4 bytes zero pad)
        let f3 = pack_buffer_slice(&[Float3::new(1.0, 2.0, 3.0)]);
        assert_eq!(f3.len(), 16);
        assert_eq!(&f3[12..16], &0.0f32.to_le_bytes());

        assert_eq!(pack_buffer_slice(&[Float4::new(1.0, 2.0, 3.0, 4.0)]).len(), 16);
        assert_eq!(pack_buffer_slice(&[Matrix2::identity()]).len(), 16);

        // Matrix3 columns padded to 16 bytes -> 48 bytes total
        let m3 = pack_buffer_slice(&[Matrix3::identity()]);
        assert_eq!(m3.len(), 48);
        assert_eq!(&m3[0..4], &1.0f32.to_le_bytes());
        assert_eq!(&m3[12..16], &0.0f32.to_le_bytes());
        assert_eq!(&m3[20..24], &1.0f32.to_le_bytes());
        assert_eq!(&m3[28..32], &0.0f32.to_le_bytes());
        assert_eq!(&m3[40..44], &1.0f32.to_le_bytes());
        assert_eq!(&m3[44..48], &0.0f32.to_le_bytes());

        // Matrix4 is 64 bytes
        assert_eq!(pack_buffer_slice(&[Matrix4::identity()]).len(), 64);
    }
}
