//! Render pipeline: vertex format, WGSL shader and the [`Renderer`] holding
//! the pipeline plus the resolution uniform.

use std::collections::HashMap;

use wgpu::util::DeviceExt;

use crate::buffer::{BufferBinding, HostBuffer};
use crate::dither::DitherAlgorithm;
use crate::shader::{
    ComputeDispatch, DispatchDims, PrimitiveTopology, RenderShaderDraw, ShaderCacheKey, ShaderDraw,
};
use crate::texture::{HostTexture, TextureBinding};

use super::dither_gpu::GpuDither;

/// Texture format for the per-pixel highlight mask attachment (`0.0` = gray, `1.0` = highlight).
const HIGHLIGHT_MASK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// Texture format for the per-pixel `dither_for()` tag attachment (stores encoded
/// [`crate::dither::DitherTag`] byte divided by 255.0).
const DITHER_TAG_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// Texture format for the 3D depth buffer (used by clip-space [`RenderShader`](crate::RenderShader)s).
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Soft ceiling on cached shader pipelines per map so long live-coding sessions
/// never leak compiled pipelines indefinitely.
const MAX_CACHED_PIPELINES: usize = 128;

/// One ordered rendering step inside a frame.
pub enum RenderStep {
    /// Clear the canvas mid-frame (e.g. `background()` called after `draw_shader()`).
    Clear(wgpu::Color),
    /// Draw a batch of fills, textured images, and strokes onto the canvas.
    Geometry {
        fills: Vec<Vertex>,
        strokes: Vec<Vertex>,
        images: Vec<crate::image::ResolvedImageDraw>,
    },
    /// Run a fullscreen [`PixelShader`](crate::PixelShader) over the current
    /// canvas framebuffer.
    Shader(ShaderDraw),
    /// Draw custom vertex+fragment geometry with a [`RenderShader`](crate::RenderShader).
    Render(RenderShaderDraw),
    /// Execute a [`ComputeShader`](crate::ComputeShader) dispatch pass.
    Compute(ComputeDispatch),
    /// Copy staged host bytes into a GPU storage buffer at offset 0 in exact step order.
    BufferWrite { buffer_idx: usize, bytes: Vec<u8> },
    /// Clear the 3D depth buffer mid-frame (`clear_depth()`).
    ClearDepth,
    /// Copy the current canvas (128-level grey + highlight layer) into a user texture.
    CanvasToTexture { texture_idx: usize },
    /// Copy a user texture onto the canvas, restoring both grey and highlight.
    TextureToCanvas {
        texture_idx: usize,
        linear: bool,
        repeat: bool,
        highlight_rgba: [f32; 4],
        dither_tag: u8,
    },
}

/// Complete ordered commands for one rendered frame.
pub struct FrameCommands {
    pub clear: wgpu::Color,
    pub steps: Vec<RenderStep>,
    pub dither: Option<(DitherAlgorithm, u8)>,
    pub dither_offset: (i32, i32),
    pub has_dither_tags: bool,
}

struct ScratchTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: (u32, u32),
}

struct MaskTarget {
    #[allow(dead_code)]
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: (u32, u32),
}

struct DepthTarget {
    #[allow(dead_code)]
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: (u32, u32),
}

struct CachedPixelPipeline {
    pipeline: wgpu::RenderPipeline,
    texture_bgl: Option<wgpu::BindGroupLayout>,
}

struct CachedRenderPipeline {
    pipeline: wgpu::RenderPipeline,
    resource_bgl: Option<wgpu::BindGroupLayout>,
}

struct CachedComputePipeline {
    pipeline: wgpu::ComputePipeline,
    resource_bgl: Option<wgpu::BindGroupLayout>,
}

/// One vertex: pixel-space position + linear RGBA color + highlight-mask flag + dither tag.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub pos: [f32; 2],
    pub color: [f32; 4],
    /// `1.0` for highlight spot-color fill vertices, `0.0` for regular gray geometry.
    pub highlight: f32,
    /// Encoded per-pixel [`crate::dither::DitherTag`] byte (`0..=255`).
    pub dither_tag: u32,
}

impl Vertex {
    /// Create a regular (non-highlight, untagged) vertex from a pixel-space position and a linear RGBA color.
    pub fn new(x: f32, y: f32, color: [f32; 4]) -> Self {
        Vertex {
            pos: [x, y],
            color,
            highlight: 0.0,
            dither_tag: 0,
        }
    }

    /// Create an untagged vertex with an explicit highlight-mask flag (`true` = spot color).
    pub fn with_highlight(x: f32, y: f32, color: [f32; 4], highlight: bool) -> Self {
        Vertex {
            pos: [x, y],
            color,
            highlight: if highlight { 1.0 } else { 0.0 },
            dither_tag: 0,
        }
    }

    /// Create a vertex with explicit highlight-mask flag and encoded per-pixel dither tag.
    pub fn with_dither(x: f32, y: f32, color: [f32; 4], highlight: bool, dither_tag: u8) -> Self {
        Vertex {
            pos: [x, y],
            color,
            highlight: if highlight { 1.0 } else { 0.0 },
            dither_tag: u32::from(dither_tag),
        }
    }
}

/// One vertex of a textured image quad (`image`/`image_size`): pixel-space
/// position + texture uv + encoded per-pixel dither tag.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ImageVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub dither_tag: u32,
}

/// Resolution uniform bound at group 0 / binding 0: canvas size in pixels.
/// Padded to 16 bytes to satisfy uniform-buffer alignment rules.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ResUniform {
    size: [f32; 4], // xy = canvas size in pixels, zw = padding
}

/// WGSL source shared by the vertex and fragment stage. The vertex stage maps
/// y-down pixel coordinates to clip space using the resolution uniform; the
/// fragment stage writes the vertex color to `@location(0)`, the explicit
/// highlight-mask flag (`0.0` or `1.0`) to `@location(1)`, and the flat
/// per-pixel dither tag byte (`tag / 255.0`) to `@location(2)`.
const SHADER: &str = r#"
struct Res {
    size: vec2<f32>,
};
@group(0) @binding(0) var<uniform> res: Res;

struct VsIn {
    @location(0) position: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) highlight: f32,
    @location(3) dither_tag: u32,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) highlight: f32,
    @location(2) @interpolate(flat) dither_tag: u32,
};

struct FsOut {
    @location(0) color: vec4<f32>,
    @location(1) mask: vec4<f32>,
    @location(2) dither_tag: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    // pixel coords (y down) -> clip space (y up)
    let ndc = vec2<f32>(
        in.position.x / res.size.x * 2.0 - 1.0,
        1.0 - in.position.y / res.size.y * 2.0,
    );
    out.clip = vec4<f32>(ndc, 0.0, 1.0);
    out.color = in.color;
    out.highlight = in.highlight;
    out.dither_tag = in.dither_tag;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    return FsOut(
        in.color,
        vec4<f32>(in.highlight, 0.0, 0.0, 1.0),
        vec4<f32>(f32(in.dither_tag) / 255.0, 0.0, 0.0, 1.0),
    );
}
"#;

/// Shader for textured image quads: same pixel->clip mapping via the shared
/// resolution uniform (group 0), plus a texture + sampler (group 1) that the
/// fragment stage samples with the interpolated uv. Fully transparent pixels
/// (`c.a <= 0.0`) are discarded so underlying color, highlight mask, and dither
/// tag remain untouched; visible pixels clear the highlight mask via alpha
/// blending and write the image draw's discrete dither tag.
const IMAGE_SHADER: &str = r#"
struct Res {
    size: vec2<f32>,
};
@group(0) @binding(0) var<uniform> res: Res;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;

struct VsIn {
    @location(0) position: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) dither_tag: u32,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) dither_tag: u32,
};

struct FsOut {
    @location(0) color: vec4<f32>,
    @location(1) mask: vec4<f32>,
    @location(2) dither_tag: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let ndc = vec2<f32>(
        in.position.x / res.size.x * 2.0 - 1.0,
        1.0 - in.position.y / res.size.y * 2.0,
    );
    out.clip = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = in.uv;
    out.dither_tag = in.dither_tag;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let c = textureSample(tex, samp, in.uv);
    if (c.a <= 0.0) {
        discard;
    }
    return FsOut(
        c,
        vec4<f32>(0.0, 0.0, 0.0, c.a),
        vec4<f32>(f32(in.dither_tag) / 255.0, 0.0, 0.0, 1.0),
    );
}
"#;

/// Fullscreen pass copying the current canvas color + highlight mask into a
/// Hipparchia [`Texture`] (`R` = 128-level grey, `G` = highlight flag, `B` = 0, `A` = 1).
const CANVAS_TO_TEX_SHADER: &str = r#"
@group(0) @binding(0) var color_tex: texture_2d<f32>;
@group(0) @binding(1) var mask_tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    var pos = array<vec2f, 3>(
        vec2f(-1.0, 1.0),
        vec2f(3.0, 1.0),
        vec2f(-1.0, -3.0),
    );
    let p = pos[i];
    var out: VsOut;
    out.pos = vec4f(p, 0.0, 1.0);
    out.uv = vec2f((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let c = textureSampleLevel(color_tex, samp, in.uv, 0.0);
    let m = textureSampleLevel(mask_tex, samp, in.uv, 0.0).r;
    let rgb = clamp(c.rgb, vec3f(0.0), vec3f(1.0));
    let luma = dot(rgb, vec3f(0.299, 0.587, 0.114));
    let gray = round(luma * 127.0) / 127.0;
    let hl = select(0.0, 1.0, m >= 0.5);
    return vec4f(gray, hl, 0.0, 1.0);
}
"#;

/// Fullscreen pass copying a Hipparchia [`Texture`] onto the canvas, restoring
/// both 128-level greyscale and highlight pixels + mask, and recording the
/// active per-pixel dither tag (packed into `highlight_rgb.a`).
const TEX_TO_CANVAS_SHADER: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> highlight_rgb: vec4f;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
};

struct FsOut {
    @location(0) color: vec4f,
    @location(1) mask: vec4f,
    @location(2) dither_tag: vec4f,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    var pos = array<vec2f, 3>(
        vec2f(-1.0, 1.0),
        vec2f(3.0, 1.0),
        vec2f(-1.0, -3.0),
    );
    let p = pos[i];
    var out: VsOut;
    out.pos = vec4f(p, 0.0, 1.0);
    out.uv = vec2f((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let px = textureSampleLevel(src_tex, samp, in.uv, 0.0);
    let a = clamp(px.a, 0.0, 1.0);
    if (a <= 0.0) {
        discard;
    }
    let tag_out = vec4f(highlight_rgb.a, 0.0, 0.0, 1.0);
    if (px.g >= 0.5) {
        return FsOut(
            vec4f(highlight_rgb.rgb, a),
            vec4f(1.0, 0.0, 0.0, a),
            tag_out,
        );
    }
    let gray = round(clamp(px.r, 0.0, 1.0) * 127.0) / 127.0;
    return FsOut(
        vec4f(gray, gray, gray, a),
        vec4f(0.0, 0.0, 0.0, a),
        tag_out,
    );
}
"#;

/// Pipeline + shared uniform, created once per target format. Fills and
/// strokes are both triangle lists (strokes are emitted as quads, see the
/// `shapes` module).
pub struct Renderer {
    target_format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    res_buffer: wgpu::Buffer,
    /// pipeline + bind group layout for textured image quads
    image_pipeline: wgpu::RenderPipeline,
    image_bind_group_layout: wgpu::BindGroupLayout,
    /// shared sampler + bind group layout + compiled pipeline cache for PixelShader passes
    shader_sampler: wgpu::Sampler,
    shader_bind_group_layout: wgpu::BindGroupLayout,
    shader_pipeline_layout: wgpu::PipelineLayout,
    shader_pipelines: HashMap<ShaderCacheKey, CachedPixelPipeline>,
    /// bind group layout + compiled pipeline cache for RenderShader passes
    render_uniform_bgl: wgpu::BindGroupLayout,
    render_pipelines: HashMap<(ShaderCacheKey, PrimitiveTopology), CachedRenderPipeline>,
    /// bind group layout + compiled pipeline cache for ComputeShader passes
    compute_uniform_bgl: wgpu::BindGroupLayout,
    compute_pipelines: HashMap<(ShaderCacheKey, DispatchDims), CachedComputePipeline>,
    /// 4 pre-created samplers for user textures: [nearest/clamp, linear/clamp, nearest/repeat, linear/repeat]
    tex_samplers: [wgpu::Sampler; 4],
    /// built-in fullscreen copy pipeline for `canvas_to_texture`
    canvas_to_tex_bgl: wgpu::BindGroupLayout,
    canvas_to_tex_pipeline: wgpu::RenderPipeline,
    /// built-in fullscreen copy pipeline for `texture_to_canvas`
    tex_to_canvas_bgl: wgpu::BindGroupLayout,
    tex_to_canvas_pipeline: wgpu::RenderPipeline,
    /// lazily created canvas copy read by PixelShader, Bayer, and BlueNoise dither passes
    scratch: Option<ScratchTarget>,
    /// lazily created R8Unorm highlight mask written by geometry passes
    mask: Option<MaskTarget>,
    /// lazily created R8Unorm per-pixel dither tag buffer written by geometry/shader draws
    tag: Option<MaskTarget>,
    /// lazily created Depth32Float buffer used by clip-space RenderShader passes
    depth: Option<DepthTarget>,
    /// scratch read copies for read-write textures bound to ComputeShader passes
    compute_tex_copies: Vec<ScratchTarget>,
    /// GPU post-process dithering pipelines (Bayer/BlueNoise fragment + Floyd compute)
    dither: GpuDither,
}

impl Renderer {
    /// Build the shader module, resolution uniform and the render pipeline for
    /// the given target `format`. Called once per render target.
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hipparchia-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        let res_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hipparchia-res"),
            size: std::mem::size_of::<ResUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hipparchia-res-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hipparchia-res-bind-group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: res_buffer.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hipparchia-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        // One vertex buffer layout matching `Vertex`: vec2 position at offset 0,
        // vec4 color at offset 8, f32 highlight at offset 24, u32 dither_tag at offset 28 (32 bytes stride).
        let vertex_buffers = [wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 8,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32,
                },
                wgpu::VertexAttribute {
                    offset: 28,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Uint32,
                },
            ],
        }];

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hipparchia-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &vertex_buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: HIGHLIGHT_MASK_FORMAT,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: DITHER_TAG_FORMAT,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // --- image pipeline: same res uniform at group 0, texture+sampler at group 1 ---
        let image_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hipparchia-image-shader"),
            source: wgpu::ShaderSource::Wgsl(IMAGE_SHADER.into()),
        });
        let image_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hipparchia-image-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let image_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hipparchia-image-pipeline-layout"),
                bind_group_layouts: &[&bind_group_layout, &image_bind_group_layout],
                push_constant_ranges: &[],
            });
        let image_vertex_buffers = [wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ImageVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 8,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Uint32,
                },
            ],
        }];
        let image_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hipparchia-image-pipeline"),
            layout: Some(&image_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &image_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &image_vertex_buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &image_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: HIGHLIGHT_MASK_FORMAT,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: DITHER_TAG_FORMAT,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // --- pixel shader shared layout & nearest clamp sampler ---
        let shader_sampler = device.create_sampler(&pixel_shader_sampler_descriptor());
        let shader_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hipparchia-pixel-shader-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        let shader_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hipparchia-pixel-shader-pipeline-layout"),
                bind_group_layouts: &[&shader_bind_group_layout],
                push_constant_ranges: &[],
            });

        // --- render shader shared layout (@group(0): @binding(0) u, @binding(1) _hp_render) ---
        let render_uniform_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hipparchia-render-shader-uniform-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        // --- compute shader shared layout (@group(0): @binding(0) u, @binding(1) _hp_dispatch) ---
        let compute_uniform_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hipparchia-compute-shader-uniform-layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        // --- 4 pre-created samplers for user Texture sampling ---
        let make_user_sampler = |linear: bool, repeat: bool| {
            let filter = if linear {
                wgpu::FilterMode::Linear
            } else {
                wgpu::FilterMode::Nearest
            };
            let address = if repeat {
                wgpu::AddressMode::Repeat
            } else {
                wgpu::AddressMode::ClampToEdge
            };
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("hipparchia-user-texture-sampler"),
                address_mode_u: address,
                address_mode_v: address,
                address_mode_w: address,
                mag_filter: filter,
                min_filter: filter,
                mipmap_filter: wgpu::FilterMode::Nearest,
                ..Default::default()
            })
        };
        let tex_samplers = [
            make_user_sampler(false, false),
            make_user_sampler(true, false),
            make_user_sampler(false, true),
            make_user_sampler(true, true),
        ];

        // --- canvas_to_texture built-in pipeline ---
        let canvas_to_tex_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hipparchia-canvas-to-tex-shader"),
            source: wgpu::ShaderSource::Wgsl(CANVAS_TO_TEX_SHADER.into()),
        });
        let canvas_to_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hipparchia-canvas-to-tex-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let canvas_to_tex_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hipparchia-canvas-to-tex-pipeline-layout"),
            bind_group_layouts: &[&canvas_to_tex_bgl],
            push_constant_ranges: &[],
        });
        let canvas_to_tex_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("hipparchia-canvas-to-tex-pipeline"),
                layout: Some(&canvas_to_tex_layout),
                vertex: wgpu::VertexState {
                    module: &canvas_to_tex_module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &canvas_to_tex_module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        // --- texture_to_canvas built-in pipeline ---
        let tex_to_canvas_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hipparchia-tex-to-canvas-shader"),
            source: wgpu::ShaderSource::Wgsl(TEX_TO_CANVAS_SHADER.into()),
        });
        let tex_to_canvas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hipparchia-tex-to-canvas-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let tex_to_canvas_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hipparchia-tex-to-canvas-pipeline-layout"),
            bind_group_layouts: &[&tex_to_canvas_bgl],
            push_constant_ranges: &[],
        });
        let tex_to_canvas_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("hipparchia-tex-to-canvas-pipeline"),
                layout: Some(&tex_to_canvas_layout),
                vertex: wgpu::VertexState {
                    module: &tex_to_canvas_module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &tex_to_canvas_module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format,
                            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: HIGHLIGHT_MASK_FORMAT,
                            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: DITHER_TAG_FORMAT,
                            blend: Some(wgpu::BlendState::REPLACE),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        let dither = GpuDither::new(device, format);

        Renderer {
            target_format: format,
            pipeline,
            bind_group,
            res_buffer,
            image_pipeline,
            image_bind_group_layout,
            shader_sampler,
            shader_bind_group_layout,
            shader_pipeline_layout,
            shader_pipelines: HashMap::new(),
            render_uniform_bgl,
            render_pipelines: HashMap::new(),
            compute_uniform_bgl,
            compute_pipelines: HashMap::new(),
            tex_samplers,
            canvas_to_tex_bgl,
            canvas_to_tex_pipeline,
            tex_to_canvas_bgl,
            tex_to_canvas_pipeline,
            scratch: None,
            mask: None,
            tag: None,
            depth: None,
            compute_tex_copies: Vec::new(),
            dither,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_geometry_pass(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        mask_view: &wgpu::TextureView,
        tag_view: &wgpu::TextureView,
        load: wgpu::LoadOp<wgpu::Color>,
        fills: &[Vertex],
        strokes: &[Vertex],
        images: &[crate::image::ResolvedImageDraw],
        image_assets: &[crate::image::Image],
    ) {
        // one fresh vertex buffer per batch (MVP: no pooling)
        let fill_buffer = (!fills.is_empty()).then(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hipparchia-fill-verts"),
                contents: bytemuck::cast_slice(fills),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });
        let stroke_buffer = (!strokes.is_empty()).then(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hipparchia-stroke-verts"),
                contents: bytemuck::cast_slice(strokes),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });

        let aux_load = match load {
            wgpu::LoadOp::Clear(_) => wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            wgpu::LoadOp::Load => wgpu::LoadOp::Load,
        };

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("hipparchia-pass"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: mask_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: aux_load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: tag_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: aux_load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });

        // single pass: fills first, then images, strokes on top
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_pipeline(&self.pipeline);
        if let Some(buf) = &fill_buffer {
            pass.set_vertex_buffer(0, buf.slice(..));
            pass.draw(0..fills.len() as u32, 0..1);
        }
        // image quads: 6 vertices per draw (two triangles), uv-mapped corners
        if !images.is_empty() {
            pass.set_pipeline(&self.image_pipeline);
            for draw in images {
                let img = &image_assets[draw.image];
                let Some(gpu) = &img.gpu else {
                    continue;
                };
                let c = draw.corners;
                let tag = u32::from(draw.dither_tag);
                let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
                let verts = [
                    ImageVertex {
                        pos: c[0],
                        uv: uv[0],
                        dither_tag: tag,
                    },
                    ImageVertex {
                        pos: c[1],
                        uv: uv[1],
                        dither_tag: tag,
                    },
                    ImageVertex {
                        pos: c[2],
                        uv: uv[2],
                        dither_tag: tag,
                    },
                    ImageVertex {
                        pos: c[0],
                        uv: uv[0],
                        dither_tag: tag,
                    },
                    ImageVertex {
                        pos: c[2],
                        uv: uv[2],
                        dither_tag: tag,
                    },
                    ImageVertex {
                        pos: c[3],
                        uv: uv[3],
                        dither_tag: tag,
                    },
                ];
                let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("hipparchia-image-verts"),
                    contents: bytemuck::cast_slice(&verts),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("hipparchia-image-bind-group"),
                    layout: &self.image_bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&gpu.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&gpu.sampler),
                        },
                    ],
                });
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_bind_group(1, &bind_group, &[]);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..6, 0..1);
            }
            // back to the shape pipeline for strokes
            pass.set_pipeline(&self.pipeline);
        }
        if let Some(buf) = &stroke_buffer {
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_vertex_buffer(0, buf.slice(..));
            pass.draw(0..strokes.len() as u32, 0..1);
        }
    }

    fn ensure_mask(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let needs_new = self.mask.as_ref().map(|m| m.size != size).unwrap_or(true);
        if needs_new {
            let texture = create_mask_texture(device, size, "hipparchia-highlight-mask");
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.mask = Some(MaskTarget {
                texture,
                view,
                size,
            });
        }
    }

    fn ensure_tag(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let needs_new = self.tag.as_ref().map(|t| t.size != size).unwrap_or(true);
        if needs_new {
            let texture = create_mask_texture(device, size, "hipparchia-dither-tag");
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.tag = Some(MaskTarget {
                texture,
                view,
                size,
            });
        }
    }

    fn ensure_scratch(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let needs_new = self
            .scratch
            .as_ref()
            .map(|s| s.size != size)
            .unwrap_or(true);
        if needs_new {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("hipparchia-shader-scratch"),
                size: wgpu::Extent3d {
                    width: size.0.max(1),
                    height: size.1.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.target_format,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.scratch = Some(ScratchTarget {
                texture,
                view,
                size,
            });
        }
    }

    fn texture_sampler(&self, linear: bool, repeat: bool) -> &wgpu::Sampler {
        let idx = usize::from(linear) | (usize::from(repeat) << 1);
        &self.tex_samplers[idx]
    }

    fn ensure_depth(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let needs_new = self.depth.as_ref().map(|d| d.size != size).unwrap_or(true);
        if needs_new {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("hipparchia-depth"),
                size: wgpu::Extent3d {
                    width: size.0.max(1),
                    height: size.1.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.depth = Some(DepthTarget {
                texture,
                view,
                size,
            });
        }
    }

    fn ensure_compute_tex_copy(&mut self, device: &wgpu::Device, slot: usize, size: (u32, u32)) {
        while self.compute_tex_copies.len() <= slot {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("hipparchia-compute-tex-copy"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.compute_tex_copies.push(ScratchTarget {
                texture,
                view,
                size: (1, 1),
            });
        }
        if self.compute_tex_copies[slot].size != size {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("hipparchia-compute-tex-copy"),
                size: wgpu::Extent3d {
                    width: size.0.max(1),
                    height: size.1.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.compute_tex_copies[slot] = ScratchTarget {
                texture,
                view,
                size,
            };
        }
    }

    /// Clear cached compiled [`PixelShader`](crate::PixelShader),
    /// [`RenderShader`](crate::RenderShader), and
    /// [`ComputeShader`](crate::ComputeShader) pipelines (e.g. on sketch reset).
    pub fn clear_shader_caches(&mut self) {
        self.shader_pipelines.clear();
        self.render_pipelines.clear();
        self.compute_pipelines.clear();
        self.compute_tex_copies.clear();
    }

    fn ensure_shader_pipeline(
        &mut self,
        device: &wgpu::Device,
        key: ShaderCacheKey,
        wgsl: &str,
        textures: &[TextureBinding],
    ) {
        if self.shader_pipelines.contains_key(&key) {
            return;
        }
        if self.shader_pipelines.len() >= MAX_CACHED_PIPELINES {
            self.shader_pipelines.clear();
        }
        let texture_bgl = (!textures.is_empty()).then(|| {
            let mut entries = Vec::with_capacity(textures.len() * 2);
            for i in 0..textures.len() {
                let tb = (i * 2) as u32;
                let sb = tb + 1;
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: tb,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                });
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: sb,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                });
            }
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hipparchia-pixel-shader-texture-layout"),
                entries: &entries,
            })
        });
        let owned_layout = texture_bgl.as_ref().map(|tbgl| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hipparchia-pixel-shader-tex-pipeline-layout"),
                bind_group_layouts: &[&self.shader_bind_group_layout, tbgl],
                push_constant_ranges: &[],
            })
        });
        let layout_ref = owned_layout
            .as_ref()
            .unwrap_or(&self.shader_pipeline_layout);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hipparchia-pixel-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hipparchia-pixel-shader-pipeline"),
            layout: Some(layout_ref),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("_hp_vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("_hp_fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: self.target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        self.shader_pipelines.insert(
            key,
            CachedPixelPipeline {
                pipeline,
                texture_bgl,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_render_pipeline(
        &mut self,
        device: &wgpu::Device,
        key: ShaderCacheKey,
        topology: PrimitiveTopology,
        clip_space: bool,
        wgsl: &str,
        buffers: &[BufferBinding],
        textures: &[TextureBinding],
    ) {
        let cache_key = (key, topology);
        if self.render_pipelines.contains_key(&cache_key) {
            return;
        }
        if self.render_pipelines.len() >= MAX_CACHED_PIPELINES {
            self.render_pipelines.clear();
        }
        let resource_bgl = (!buffers.is_empty() || !textures.is_empty()).then(|| {
            let mut entries = Vec::with_capacity(buffers.len() + textures.len() * 2);
            let mut next_binding = 0u32;
            for b in buffers {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: next_binding,
                    visibility: b.visibility.to_wgpu_render(),
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
                next_binding += 1;
            }
            for t in textures {
                let vis = t.visibility.to_wgpu_render();
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: next_binding,
                    visibility: vis,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                });
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: next_binding + 1,
                    visibility: vis,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                });
                next_binding += 2;
            }
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hipparchia-render-shader-resource-layout"),
                entries: &entries,
            })
        });
        let pipeline_layout = if let Some(ref rbgl) = resource_bgl {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hipparchia-render-shader-pipeline-layout"),
                bind_group_layouts: &[&self.render_uniform_bgl, rbgl],
                push_constant_ranges: &[],
            })
        } else {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hipparchia-render-shader-pipeline-layout"),
                bind_group_layouts: &[&self.render_uniform_bgl],
                push_constant_ranges: &[],
            })
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hipparchia-render-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let depth_stencil = clip_space.then_some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hipparchia-render-shader-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(topology.vertex_entry_point()),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("_hp_fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: self.target_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: HIGHLIGHT_MASK_FORMAT,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: DITHER_TAG_FORMAT,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState {
                topology: topology.to_wgpu(),
                ..Default::default()
            },
            depth_stencil,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        self.render_pipelines.insert(
            cache_key,
            CachedRenderPipeline {
                pipeline,
                resource_bgl,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_compute_pipeline(
        &mut self,
        device: &wgpu::Device,
        key: ShaderCacheKey,
        dims: DispatchDims,
        wgsl: &str,
        buffers: &[BufferBinding],
        textures: &[TextureBinding],
    ) {
        let cache_key = (key, dims);
        if self.compute_pipelines.contains_key(&cache_key) {
            return;
        }
        if self.compute_pipelines.len() >= MAX_CACHED_PIPELINES {
            self.compute_pipelines.clear();
        }
        let resource_bgl = (!buffers.is_empty() || !textures.is_empty()).then(|| {
            let mut entries = Vec::with_capacity(buffers.len() + textures.len() * 3);
            let mut next_binding = 0u32;
            for b in buffers {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: next_binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage {
                            read_only: !b.writable,
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
                next_binding += 1;
            }
            for t in textures {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: next_binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                });
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: next_binding + 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                });
                next_binding += 2;
                if t.writable {
                    entries.push(wgpu::BindGroupLayoutEntry {
                        binding: next_binding,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    });
                    next_binding += 1;
                }
            }
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hipparchia-compute-shader-resource-layout"),
                entries: &entries,
            })
        });
        let pipeline_layout = if let Some(ref rbgl) = resource_bgl {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hipparchia-compute-shader-pipeline-layout"),
                bind_group_layouts: &[&self.compute_uniform_bgl, rbgl],
                push_constant_ranges: &[],
            })
        } else {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hipparchia-compute-shader-pipeline-layout"),
                bind_group_layouts: &[&self.compute_uniform_bgl],
                push_constant_ranges: &[],
            })
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hipparchia-compute-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hipparchia-compute-shader-pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(dims.entry_point()),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        self.compute_pipelines.insert(
            cache_key,
            CachedComputePipeline {
                pipeline,
                resource_bgl,
            },
        );
    }

    /// Record a complete ordered frame (geometry batches, compute dispatches,
    /// buffer writes, texture copies, render shaders, and pixel shaders) into `encoder`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_texture: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        size: (u32, u32),
        frame: &FrameCommands,
        image_assets: &[crate::image::Image],
        buffers: &[HostBuffer],
        textures: &[HostTexture],
    ) {
        queue.write_buffer(
            &self.res_buffer,
            0,
            bytemuck::bytes_of(&ResUniform {
                size: [size.0 as f32, size.1 as f32, 0.0, 0.0],
            }),
        );

        self.ensure_mask(device, size);
        self.ensure_tag(device, size);

        let mut cleared = false;
        let mut depth_cleared = false;
        for step in &frame.steps {
            match step {
                RenderStep::Clear(color) => {
                    let mask_view = &self.mask.as_ref().unwrap().view;
                    let tag_view = &self.tag.as_ref().unwrap().view;
                    self.render_geometry_pass(
                        device,
                        encoder,
                        target_view,
                        mask_view,
                        tag_view,
                        wgpu::LoadOp::Clear(*color),
                        &[],
                        &[],
                        &[],
                        image_assets,
                    );
                    cleared = true;
                    depth_cleared = false;
                }
                RenderStep::ClearDepth => {
                    depth_cleared = false;
                }
                RenderStep::Geometry {
                    fills,
                    strokes,
                    images,
                } => {
                    let load = if !cleared {
                        cleared = true;
                        wgpu::LoadOp::Clear(frame.clear)
                    } else {
                        wgpu::LoadOp::Load
                    };
                    let mask_view = &self.mask.as_ref().unwrap().view;
                    let tag_view = &self.tag.as_ref().unwrap().view;
                    self.render_geometry_pass(
                        device,
                        encoder,
                        target_view,
                        mask_view,
                        tag_view,
                        load,
                        fills,
                        strokes,
                        images,
                        image_assets,
                    );
                }
                RenderStep::Shader(draw) => {
                    if !cleared {
                        let mask_view = &self.mask.as_ref().unwrap().view;
                        let tag_view = &self.tag.as_ref().unwrap().view;
                        self.render_geometry_pass(
                            device,
                            encoder,
                            target_view,
                            mask_view,
                            tag_view,
                            wgpu::LoadOp::Clear(frame.clear),
                            &[],
                            &[],
                            &[],
                            image_assets,
                        );
                        cleared = true;
                    }
                    if size.0 == 0 || size.1 == 0 {
                        continue;
                    }
                    let gpu_texs: Option<Vec<(&wgpu::TextureView, &TextureBinding)>> = draw
                        .textures
                        .iter()
                        .map(|t| {
                            textures
                                .get(t.texture_idx)
                                .and_then(|ht| ht.gpu.as_ref())
                                .map(|g| (&g.view, t))
                        })
                        .collect();
                    let Some(gpu_texs) = gpu_texs else {
                        continue;
                    };

                    self.ensure_scratch(device, size);
                    self.ensure_shader_pipeline(device, draw.key, &draw.wgsl, &draw.textures);

                    let scratch = self.scratch.as_ref().unwrap();
                    let mask = self.mask.as_ref().unwrap();
                    encoder.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: target_texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: &scratch.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d {
                            width: size.0,
                            height: size.1,
                            depth_or_array_layers: 1,
                        },
                    );

                    let uniform_buf =
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("hipparchia-pixel-shader-uniforms"),
                            contents: &draw.uniform_bytes,
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hipparchia-pixel-shader-bind-group"),
                        layout: &self.shader_bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&scratch.view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&self.shader_sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: uniform_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(&mask.view),
                            },
                        ],
                    });
                    let cached = &self.shader_pipelines[&draw.key];
                    let tex_bg = cached.texture_bgl.as_ref().map(|tbgl| {
                        let mut entries = Vec::with_capacity(gpu_texs.len() * 2);
                        for (i, (view, tb)) in gpu_texs.iter().enumerate() {
                            let b = (i * 2) as u32;
                            entries.push(wgpu::BindGroupEntry {
                                binding: b,
                                resource: wgpu::BindingResource::TextureView(view),
                            });
                            entries.push(wgpu::BindGroupEntry {
                                binding: b + 1,
                                resource: wgpu::BindingResource::Sampler(
                                    self.texture_sampler(tb.linear, tb.repeat),
                                ),
                            });
                        }
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("hipparchia-pixel-shader-texture-bind-group"),
                            layout: tbgl,
                            entries: &entries,
                        })
                    });
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("hipparchia-pixel-shader-pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: target_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            occlusion_query_set: None,
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&cached.pipeline);
                        pass.set_bind_group(0, &bind_group, &[]);
                        if let Some(ref tbg) = tex_bg {
                            pass.set_bind_group(1, tbg, &[]);
                        }
                        pass.draw(0..3, 0..1);
                    }
                    // When an explicit `dither_for()` / `no_dither_for()` is active for
                    // `draw_shader`, stamp the tag buffer across the canvas (highlight
                    // pixels still bypass dithering via `mask_view`). When untagged (0),
                    // preserve existing per-pixel tags so fullscreen post-effects keep
                    // the tags of shapes drawn before them.
                    if draw.dither_tag != 0 {
                        let tag_view = &self.tag.as_ref().unwrap().view;
                        let tag_val = f64::from(draw.dither_tag) / 255.0;
                        let _tag_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("hipparchia-pixel-shader-tag-pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: tag_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color {
                                        r: tag_val,
                                        g: 0.0,
                                        b: 0.0,
                                        a: 1.0,
                                    }),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            occlusion_query_set: None,
                            timestamp_writes: None,
                        });
                    }
                }
                RenderStep::Render(draw) => {
                    if !cleared {
                        let mask_view = &self.mask.as_ref().unwrap().view;
                        let tag_view = &self.tag.as_ref().unwrap().view;
                        self.render_geometry_pass(
                            device,
                            encoder,
                            target_view,
                            mask_view,
                            tag_view,
                            wgpu::LoadOp::Clear(frame.clear),
                            &[],
                            &[],
                            &[],
                            image_assets,
                        );
                        cleared = true;
                    }
                    if size.0 == 0
                        || size.1 == 0
                        || draw.vertex_count == 0
                        || draw.instance_count == 0
                    {
                        continue;
                    }
                    let gpu_bufs: Option<Vec<&wgpu::Buffer>> = draw
                        .buffers
                        .iter()
                        .map(|b| buffers.get(b.buffer_idx).and_then(|hb| hb.gpu.as_ref()))
                        .collect();
                    let Some(gpu_bufs) = gpu_bufs else {
                        continue;
                    };
                    let gpu_texs: Option<Vec<(&wgpu::TextureView, &TextureBinding)>> = draw
                        .textures
                        .iter()
                        .map(|t| {
                            textures
                                .get(t.texture_idx)
                                .and_then(|ht| ht.gpu.as_ref())
                                .map(|g| (&g.view, t))
                        })
                        .collect();
                    let Some(gpu_texs) = gpu_texs else {
                        continue;
                    };

                    if draw.clip_space {
                        self.ensure_depth(device, size);
                    }
                    self.ensure_render_pipeline(
                        device,
                        draw.key,
                        draw.topology,
                        draw.clip_space,
                        &draw.wgsl,
                        &draw.buffers,
                        &draw.textures,
                    );

                    let uniform_buf =
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("hipparchia-render-shader-uniforms"),
                            contents: &draw.uniform_bytes,
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("hipparchia-render-shader-params"),
                        contents: &draw.render_params_bytes,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hipparchia-render-shader-bind-group"),
                        layout: &self.render_uniform_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniform_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: params_buf.as_entire_binding(),
                            },
                        ],
                    });
                    let cached = &self.render_pipelines[&(draw.key, draw.topology)];
                    let resource_bg = cached.resource_bgl.as_ref().map(|bgl| {
                        let mut entries = Vec::with_capacity(gpu_bufs.len() + gpu_texs.len() * 2);
                        let mut next_binding = 0u32;
                        for buf in &gpu_bufs {
                            entries.push(wgpu::BindGroupEntry {
                                binding: next_binding,
                                resource: buf.as_entire_binding(),
                            });
                            next_binding += 1;
                        }
                        for (view, tb) in &gpu_texs {
                            entries.push(wgpu::BindGroupEntry {
                                binding: next_binding,
                                resource: wgpu::BindingResource::TextureView(view),
                            });
                            entries.push(wgpu::BindGroupEntry {
                                binding: next_binding + 1,
                                resource: wgpu::BindingResource::Sampler(
                                    self.texture_sampler(tb.linear, tb.repeat),
                                ),
                            });
                            next_binding += 2;
                        }
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("hipparchia-render-shader-resource-bind-group"),
                            layout: bgl,
                            entries: &entries,
                        })
                    });

                    let mask_view = &self.mask.as_ref().unwrap().view;
                    let tag_view = &self.tag.as_ref().unwrap().view;
                    let depth_attachment = if draw.clip_space {
                        let load = if !depth_cleared {
                            depth_cleared = true;
                            wgpu::LoadOp::Clear(1.0)
                        } else {
                            wgpu::LoadOp::Load
                        };
                        Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.depth.as_ref().unwrap().view,
                            depth_ops: Some(wgpu::Operations {
                                load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        })
                    } else {
                        None
                    };
                    let draw_verts = if draw.topology == PrimitiveTopology::Quads {
                        draw.vertex_count.saturating_mul(6)
                    } else {
                        draw.vertex_count
                    };
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("hipparchia-render-shader-pass"),
                        color_attachments: &[
                            Some(wgpu::RenderPassColorAttachment {
                                view: target_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: mask_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: tag_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                        ],
                        depth_stencil_attachment: depth_attachment,
                        occlusion_query_set: None,
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&cached.pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    if let Some(ref rbg) = resource_bg {
                        pass.set_bind_group(1, rbg, &[]);
                    }
                    pass.draw(0..draw_verts, 0..draw.instance_count);
                }
                RenderStep::Compute(dispatch) => {
                    if dispatch.counts[0] == 0 || dispatch.counts[1] == 0 || dispatch.counts[2] == 0
                    {
                        continue;
                    }
                    let gpu_bufs: Option<Vec<&wgpu::Buffer>> = dispatch
                        .buffers
                        .iter()
                        .map(|b| buffers.get(b.buffer_idx).and_then(|hb| hb.gpu.as_ref()))
                        .collect();
                    let Some(gpu_bufs) = gpu_bufs else {
                        continue;
                    };
                    let gpu_texs: Option<
                        Vec<(&HostTexture, &crate::texture::GpuTexture, &TextureBinding)>,
                    > = dispatch
                        .textures
                        .iter()
                        .map(|t| {
                            textures
                                .get(t.texture_idx)
                                .and_then(|ht| ht.gpu.as_ref().map(|g| (ht, g, t)))
                        })
                        .collect();
                    let Some(gpu_texs) = gpu_texs else {
                        continue;
                    };

                    // Snapshot each writable texture into a read copy before the compute pass
                    // so WGSL can sample/load `<name>` while writing `<name>_out` without
                    // violating WebGPU's texture usage exclusivity rules.
                    let mut copy_slot_for_tex: Vec<Option<usize>> =
                        Vec::with_capacity(gpu_texs.len());
                    let mut next_copy_slot = 0usize;
                    for &(ht, gpu, tb) in &gpu_texs {
                        if tb.writable {
                            let slot = next_copy_slot;
                            next_copy_slot += 1;
                            self.ensure_compute_tex_copy(device, slot, (ht.width, ht.height));
                            let copy = &self.compute_tex_copies[slot];
                            encoder.copy_texture_to_texture(
                                wgpu::TexelCopyTextureInfo {
                                    texture: &gpu.texture,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                wgpu::TexelCopyTextureInfo {
                                    texture: &copy.texture,
                                    mip_level: 0,
                                    origin: wgpu::Origin3d::ZERO,
                                    aspect: wgpu::TextureAspect::All,
                                },
                                wgpu::Extent3d {
                                    width: ht.width,
                                    height: ht.height,
                                    depth_or_array_layers: 1,
                                },
                            );
                            copy_slot_for_tex.push(Some(slot));
                        } else {
                            copy_slot_for_tex.push(None);
                        }
                    }

                    self.ensure_compute_pipeline(
                        device,
                        dispatch.key,
                        dispatch.dims,
                        &dispatch.wgsl,
                        &dispatch.buffers,
                        &dispatch.textures,
                    );

                    let uniform_buf =
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("hipparchia-compute-shader-uniforms"),
                            contents: &dispatch.uniform_bytes,
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                    let dispatch_raw: [u32; 4] = [
                        dispatch.counts[0],
                        dispatch.counts[1],
                        dispatch.counts[2],
                        0,
                    ];
                    let dispatch_buf =
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("hipparchia-compute-dispatch-counts"),
                            contents: bytemuck::cast_slice(&dispatch_raw),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hipparchia-compute-shader-bind-group"),
                        layout: &self.compute_uniform_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniform_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: dispatch_buf.as_entire_binding(),
                            },
                        ],
                    });
                    let cached = &self.compute_pipelines[&(dispatch.key, dispatch.dims)];
                    let resource_bg = cached.resource_bgl.as_ref().map(|bgl| {
                        let mut entries = Vec::with_capacity(gpu_bufs.len() + gpu_texs.len() * 3);
                        let mut next_binding = 0u32;
                        for buf in &gpu_bufs {
                            entries.push(wgpu::BindGroupEntry {
                                binding: next_binding,
                                resource: buf.as_entire_binding(),
                            });
                            next_binding += 1;
                        }
                        for ((_, gpu, tb), copy_slot) in
                            gpu_texs.iter().zip(copy_slot_for_tex.iter())
                        {
                            let read_view = match copy_slot {
                                Some(slot) => &self.compute_tex_copies[*slot].view,
                                None => &gpu.view,
                            };
                            entries.push(wgpu::BindGroupEntry {
                                binding: next_binding,
                                resource: wgpu::BindingResource::TextureView(read_view),
                            });
                            entries.push(wgpu::BindGroupEntry {
                                binding: next_binding + 1,
                                resource: wgpu::BindingResource::Sampler(
                                    self.texture_sampler(tb.linear, tb.repeat),
                                ),
                            });
                            next_binding += 2;
                            if tb.writable {
                                entries.push(wgpu::BindGroupEntry {
                                    binding: next_binding,
                                    resource: wgpu::BindingResource::TextureView(&gpu.view),
                                });
                                next_binding += 1;
                            }
                        }
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("hipparchia-compute-shader-resource-bind-group"),
                            layout: bgl,
                            entries: &entries,
                        })
                    });

                    let [wx, wy, wz] = dispatch.dims.workgroup_counts(dispatch.counts);
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("hipparchia-compute-shader-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&cached.pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    if let Some(ref rbg) = resource_bg {
                        pass.set_bind_group(1, rbg, &[]);
                    }
                    pass.dispatch_workgroups(wx, wy, wz);
                }
                RenderStep::BufferWrite { buffer_idx, bytes } => {
                    if bytes.is_empty() {
                        continue;
                    }
                    let Some(dst) = buffers.get(*buffer_idx).and_then(|hb| hb.gpu.as_ref()) else {
                        continue;
                    };
                    if (bytes.len() as u64) > dst.size() {
                        continue;
                    }
                    let staging = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("hipparchia-buffer-write-staging"),
                        contents: bytes,
                        usage: wgpu::BufferUsages::COPY_SRC,
                    });
                    encoder.copy_buffer_to_buffer(&staging, 0, dst, 0, bytes.len() as u64);
                }
                RenderStep::CanvasToTexture { texture_idx } => {
                    if !cleared {
                        let mask_view = &self.mask.as_ref().unwrap().view;
                        let tag_view = &self.tag.as_ref().unwrap().view;
                        self.render_geometry_pass(
                            device,
                            encoder,
                            target_view,
                            mask_view,
                            tag_view,
                            wgpu::LoadOp::Clear(frame.clear),
                            &[],
                            &[],
                            &[],
                            image_assets,
                        );
                        cleared = true;
                    }
                    if size.0 == 0 || size.1 == 0 {
                        continue;
                    }
                    let Some(dst_gpu) = textures.get(*texture_idx).and_then(|ht| ht.gpu.as_ref())
                    else {
                        continue;
                    };
                    let mask_view = &self.mask.as_ref().unwrap().view;
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hipparchia-canvas-to-tex-bg"),
                        layout: &self.canvas_to_tex_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(target_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(mask_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(&self.shader_sampler),
                            },
                        ],
                    });
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("hipparchia-canvas-to-tex-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &dst_gpu.view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        occlusion_query_set: None,
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.canvas_to_tex_pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.draw(0..3, 0..1);
                }
                RenderStep::TextureToCanvas {
                    texture_idx,
                    linear,
                    repeat,
                    highlight_rgba,
                    dither_tag,
                } => {
                    if !cleared {
                        let mask_view = &self.mask.as_ref().unwrap().view;
                        let tag_view = &self.tag.as_ref().unwrap().view;
                        self.render_geometry_pass(
                            device,
                            encoder,
                            target_view,
                            mask_view,
                            tag_view,
                            wgpu::LoadOp::Clear(frame.clear),
                            &[],
                            &[],
                            &[],
                            image_assets,
                        );
                        cleared = true;
                    }
                    if size.0 == 0 || size.1 == 0 {
                        continue;
                    }
                    let Some(src_gpu) = textures.get(*texture_idx).and_then(|ht| ht.gpu.as_ref())
                    else {
                        continue;
                    };
                    let params = [
                        highlight_rgba[0],
                        highlight_rgba[1],
                        highlight_rgba[2],
                        f32::from(*dither_tag) / 255.0,
                    ];
                    let hl_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("hipparchia-tex-to-canvas-hl"),
                        contents: bytemuck::cast_slice(&params),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hipparchia-tex-to-canvas-bg"),
                        layout: &self.tex_to_canvas_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&src_gpu.view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(
                                    self.texture_sampler(*linear, *repeat),
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: hl_buf.as_entire_binding(),
                            },
                        ],
                    });
                    let mask_view = &self.mask.as_ref().unwrap().view;
                    let tag_view = &self.tag.as_ref().unwrap().view;
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("hipparchia-tex-to-canvas-pass"),
                        color_attachments: &[
                            Some(wgpu::RenderPassColorAttachment {
                                view: target_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: mask_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: tag_view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                        ],
                        depth_stencil_attachment: None,
                        occlusion_query_set: None,
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.tex_to_canvas_pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
        }

        if !cleared {
            let mask_view = &self.mask.as_ref().unwrap().view;
            let tag_view = &self.tag.as_ref().unwrap().view;
            self.render_geometry_pass(
                device,
                encoder,
                target_view,
                mask_view,
                tag_view,
                wgpu::LoadOp::Clear(frame.clear),
                &[],
                &[],
                &[],
                image_assets,
            );
        }

        if frame.dither.is_some() || frame.has_dither_tags {
            self.ensure_scratch(device, size);
            let scratch = self.scratch.as_ref().unwrap();
            let mask = self.mask.as_ref().unwrap();
            let tag = self.tag.as_ref().unwrap();
            self.dither.encode(
                device,
                queue,
                encoder,
                target_texture,
                target_view,
                &scratch.texture,
                &scratch.view,
                &mask.view,
                &tag.view,
                size,
                frame.dither,
                frame.has_dither_tags,
                frame.dither_offset,
            );
        }
    }

    /// Record one frame into `encoder`: clear `view` with `clear`, then draw
    /// `fills` and `strokes` (both triangle lists) with the shared pipeline.
    /// `size` is the canvas size in pixels, uploaded as the resolution uniform.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        size: (u32, u32),
        clear: wgpu::Color,
        fills: &[Vertex],
        strokes: &[Vertex],
        images: &[crate::image::ResolvedImageDraw],
        image_assets: &[crate::image::Image],
    ) {
        // upload the canvas size for the vertex shader
        queue.write_buffer(
            &self.res_buffer,
            0,
            bytemuck::bytes_of(&ResUniform {
                size: [size.0 as f32, size.1 as f32, 0.0, 0.0],
            }),
        );
        let mask_tex = create_mask_texture(device, size, "hipparchia-highlight-mask");
        let mask_view = mask_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let tag_tex = create_mask_texture(device, size, "hipparchia-dither-tag");
        let tag_view = tag_tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.render_geometry_pass(
            device,
            encoder,
            view,
            &mask_view,
            &tag_view,
            wgpu::LoadOp::Clear(clear),
            fills,
            strokes,
            images,
            image_assets,
        );
    }
}

pub(crate) fn pixel_shader_sampler_descriptor() -> wgpu::SamplerDescriptor<'static> {
    wgpu::SamplerDescriptor {
        label: Some("hipparchia-pixel-shader-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Nearest,
        min_filter: wgpu::FilterMode::Nearest,
        mipmap_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    }
}

fn create_mask_texture(device: &wgpu::Device, size: (u32, u32), label: &str) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.0.max(1),
            height: size.1.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HIGHLIGHT_MASK_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_shader_sampler_uses_nearest_filtering() {
        let desc = pixel_shader_sampler_descriptor();
        assert_eq!(desc.mag_filter, wgpu::FilterMode::Nearest);
        assert_eq!(desc.min_filter, wgpu::FilterMode::Nearest);
        assert_eq!(desc.mipmap_filter, wgpu::FilterMode::Nearest);
    }
}
