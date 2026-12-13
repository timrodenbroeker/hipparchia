//! Render pipeline: vertex format, WGSL shader and the [`Renderer`] holding
//! the pipeline plus the resolution uniform.

use std::collections::HashMap;

use wgpu::util::DeviceExt;

use crate::buffer::{BufferBinding, HostBuffer};
use crate::dither::DitherAlgorithm;
use crate::shader::{
    ComputeDispatch, DispatchDims, PrimitiveTopology, RenderShaderDraw, ShaderCacheKey, ShaderDraw,
};

use super::dither_gpu::GpuDither;

/// Texture format for the per-pixel highlight mask attachment (`0.0` = gray, `1.0` = highlight).
const HIGHLIGHT_MASK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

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
    BufferWrite {
        buffer_idx: usize,
        bytes: Vec<u8>,
    },
}

/// Complete ordered commands for one rendered frame.
pub struct FrameCommands {
    pub clear: wgpu::Color,
    pub steps: Vec<RenderStep>,
    pub dither: Option<(DitherAlgorithm, u8)>,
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

struct CachedRenderPipeline {
    pipeline: wgpu::RenderPipeline,
    storage_bgl: Option<wgpu::BindGroupLayout>,
}

struct CachedComputePipeline {
    pipeline: wgpu::ComputePipeline,
    storage_bgl: Option<wgpu::BindGroupLayout>,
}

/// One vertex: pixel-space position + linear RGBA color + highlight-mask flag.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub pos: [f32; 2],
    pub color: [f32; 4],
    /// `1.0` for highlight spot-color fill vertices, `0.0` for regular gray geometry.
    pub highlight: f32,
}

impl Vertex {
    /// Create a regular (non-highlight) vertex from a pixel-space position and a linear RGBA color.
    pub fn new(x: f32, y: f32, color: [f32; 4]) -> Self {
        Vertex {
            pos: [x, y],
            color,
            highlight: 0.0,
        }
    }

    /// Create a vertex with an explicit highlight-mask flag (`true` = spot color).
    pub fn with_highlight(x: f32, y: f32, color: [f32; 4], highlight: bool) -> Self {
        Vertex {
            pos: [x, y],
            color,
            highlight: if highlight { 1.0 } else { 0.0 },
        }
    }
}

/// One vertex of a textured image quad (`image`/`image_size`): pixel-space
/// position + texture uv.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ImageVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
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
/// fragment stage writes the vertex color to `@location(0)` and the explicit
/// highlight-mask flag (`0.0` or `1.0`) to `@location(1)`.
const SHADER: &str = r#"
struct Res {
    size: vec2<f32>,
};
@group(0) @binding(0) var<uniform> res: Res;

struct VsIn {
    @location(0) position: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) highlight: f32,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) highlight: f32,
};

struct FsOut {
    @location(0) color: vec4<f32>,
    @location(1) mask: vec4<f32>,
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
    return out;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    return FsOut(in.color, vec4<f32>(in.highlight, 0.0, 0.0, 1.0));
}
"#;

/// Shader for textured image quads: same pixel->clip mapping via the shared
/// resolution uniform (group 0), plus a texture + sampler (group 1) that the
/// fragment stage samples with the interpolated uv. Images are grayscale, so
/// opaque image pixels clear the highlight mask while transparent pixels leave
/// the underlying highlight mask intact via alpha blending.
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
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct FsOut {
    @location(0) color: vec4<f32>,
    @location(1) mask: vec4<f32>,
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
    return out;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let c = textureSample(tex, samp, in.uv);
    return FsOut(c, vec4<f32>(0.0, 0.0, 0.0, c.a));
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
    shader_pipelines: HashMap<ShaderCacheKey, wgpu::RenderPipeline>,
    /// bind group layout + compiled pipeline cache for RenderShader passes
    render_uniform_bgl: wgpu::BindGroupLayout,
    render_pipelines: HashMap<(ShaderCacheKey, PrimitiveTopology), CachedRenderPipeline>,
    /// bind group layout + compiled pipeline cache for ComputeShader passes
    compute_uniform_bgl: wgpu::BindGroupLayout,
    compute_pipelines: HashMap<(ShaderCacheKey, DispatchDims), CachedComputePipeline>,
    /// lazily created canvas copy read by PixelShader and Bayer dither passes
    scratch: Option<ScratchTarget>,
    /// lazily created R8Unorm highlight mask written by geometry passes
    mask: Option<MaskTarget>,
    /// GPU post-process dithering pipelines (Bayer fragment + Floyd compute)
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
        // vec4 color at offset 8, f32 highlight at offset 24 (28 bytes stride).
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
        let image_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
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
            scratch: None,
            mask: None,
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

        let mask_load = match load {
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
                        load: mask_load,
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
                let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
                let verts = [
                    ImageVertex { pos: c[0], uv: uv[0] },
                    ImageVertex { pos: c[1], uv: uv[1] },
                    ImageVertex { pos: c[2], uv: uv[2] },
                    ImageVertex { pos: c[0], uv: uv[0] },
                    ImageVertex { pos: c[2], uv: uv[2] },
                    ImageVertex { pos: c[3], uv: uv[3] },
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
        let needs_new = self
            .mask
            .as_ref()
            .map(|m| m.size != size)
            .unwrap_or(true);
        if needs_new {
            let texture = create_mask_texture(device, size);
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.mask = Some(MaskTarget {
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

    /// Clear cached compiled [`PixelShader`](crate::PixelShader),
    /// [`RenderShader`](crate::RenderShader), and
    /// [`ComputeShader`](crate::ComputeShader) pipelines (e.g. on sketch reset).
    pub fn clear_shader_caches(&mut self) {
        self.shader_pipelines.clear();
        self.render_pipelines.clear();
        self.compute_pipelines.clear();
    }

    fn ensure_shader_pipeline(
        &mut self,
        device: &wgpu::Device,
        key: ShaderCacheKey,
        wgsl: &str,
    ) {
        if self.shader_pipelines.contains_key(&key) {
            return;
        }
        if self.shader_pipelines.len() >= MAX_CACHED_PIPELINES {
            self.shader_pipelines.clear();
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hipparchia-pixel-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hipparchia-pixel-shader-pipeline"),
            layout: Some(&self.shader_pipeline_layout),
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
        self.shader_pipelines.insert(key, pipeline);
    }

    fn ensure_render_pipeline(
        &mut self,
        device: &wgpu::Device,
        key: ShaderCacheKey,
        topology: PrimitiveTopology,
        wgsl: &str,
        buffers: &[BufferBinding],
    ) {
        let cache_key = (key, topology);
        if self.render_pipelines.contains_key(&cache_key) {
            return;
        }
        if self.render_pipelines.len() >= MAX_CACHED_PIPELINES {
            self.render_pipelines.clear();
        }
        let storage_bgl = (!buffers.is_empty()).then(|| {
            let entries: Vec<wgpu::BindGroupLayoutEntry> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupLayoutEntry {
                    binding: i as u32,
                    visibility: b.visibility.to_wgpu_render(),
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect();
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hipparchia-render-shader-storage-layout"),
                entries: &entries,
            })
        });
        let pipeline_layout = if let Some(ref sbgl) = storage_bgl {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hipparchia-render-shader-pipeline-layout"),
                bind_group_layouts: &[&self.render_uniform_bgl, sbgl],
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
                ],
            }),
            primitive: wgpu::PrimitiveState {
                topology: topology.to_wgpu(),
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        self.render_pipelines.insert(
            cache_key,
            CachedRenderPipeline {
                pipeline,
                storage_bgl,
            },
        );
    }

    fn ensure_compute_pipeline(
        &mut self,
        device: &wgpu::Device,
        key: ShaderCacheKey,
        dims: DispatchDims,
        wgsl: &str,
        buffers: &[BufferBinding],
    ) {
        let cache_key = (key, dims);
        if self.compute_pipelines.contains_key(&cache_key) {
            return;
        }
        if self.compute_pipelines.len() >= MAX_CACHED_PIPELINES {
            self.compute_pipelines.clear();
        }
        let storage_bgl = (!buffers.is_empty()).then(|| {
            let entries: Vec<wgpu::BindGroupLayoutEntry> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupLayoutEntry {
                    binding: i as u32,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage {
                            read_only: !b.writable,
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect();
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hipparchia-compute-shader-storage-layout"),
                entries: &entries,
            })
        });
        let pipeline_layout = if let Some(ref sbgl) = storage_bgl {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hipparchia-compute-shader-pipeline-layout"),
                bind_group_layouts: &[&self.compute_uniform_bgl, sbgl],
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
                storage_bgl,
            },
        );
    }

    /// Record a complete ordered frame (geometry batches, compute dispatches,
    /// buffer writes, render shaders, and pixel shaders) into `encoder`.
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
    ) {
        queue.write_buffer(
            &self.res_buffer,
            0,
            bytemuck::bytes_of(&ResUniform {
                size: [size.0 as f32, size.1 as f32, 0.0, 0.0],
            }),
        );

        self.ensure_mask(device, size);

        let mut cleared = false;
        for step in &frame.steps {
            match step {
                RenderStep::Clear(color) => {
                    let mask_view = &self.mask.as_ref().unwrap().view;
                    self.render_geometry_pass(
                        device,
                        encoder,
                        target_view,
                        mask_view,
                        wgpu::LoadOp::Clear(*color),
                        &[],
                        &[],
                        &[],
                        image_assets,
                    );
                    cleared = true;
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
                    self.render_geometry_pass(
                        device,
                        encoder,
                        target_view,
                        mask_view,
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
                        self.render_geometry_pass(
                            device,
                            encoder,
                            target_view,
                            mask_view,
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
                    self.ensure_scratch(device, size);
                    self.ensure_shader_pipeline(device, draw.key, &draw.wgsl);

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

                    let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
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
                    let pipeline = &self.shader_pipelines[&draw.key];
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
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.draw(0..3, 0..1);
                }
                RenderStep::Render(draw) => {
                    if !cleared {
                        let mask_view = &self.mask.as_ref().unwrap().view;
                        self.render_geometry_pass(
                            device,
                            encoder,
                            target_view,
                            mask_view,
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

                    self.ensure_render_pipeline(
                        device,
                        draw.key,
                        draw.topology,
                        &draw.wgsl,
                        &draw.buffers,
                    );

                    let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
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
                    let storage_bg = cached.storage_bgl.as_ref().map(|bgl| {
                        let entries: Vec<wgpu::BindGroupEntry<'_>> = gpu_bufs
                            .iter()
                            .enumerate()
                            .map(|(i, buf)| wgpu::BindGroupEntry {
                                binding: i as u32,
                                resource: buf.as_entire_binding(),
                            })
                            .collect();
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("hipparchia-render-shader-storage-bind-group"),
                            layout: bgl,
                            entries: &entries,
                        })
                    });

                    let mask_view = &self.mask.as_ref().unwrap().view;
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
                        ],
                        depth_stencil_attachment: None,
                        occlusion_query_set: None,
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&cached.pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    if let Some(ref sbg) = storage_bg {
                        pass.set_bind_group(1, sbg, &[]);
                    }
                    pass.draw(0..draw_verts, 0..draw.instance_count);
                }
                RenderStep::Compute(dispatch) => {
                    if dispatch.counts[0] == 0
                        || dispatch.counts[1] == 0
                        || dispatch.counts[2] == 0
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

                    self.ensure_compute_pipeline(
                        device,
                        dispatch.key,
                        dispatch.dims,
                        &dispatch.wgsl,
                        &dispatch.buffers,
                    );

                    let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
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
                    let dispatch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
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
                    let storage_bg = cached.storage_bgl.as_ref().map(|bgl| {
                        let entries: Vec<wgpu::BindGroupEntry<'_>> = gpu_bufs
                            .iter()
                            .enumerate()
                            .map(|(i, buf)| wgpu::BindGroupEntry {
                                binding: i as u32,
                                resource: buf.as_entire_binding(),
                            })
                            .collect();
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("hipparchia-compute-shader-storage-bind-group"),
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
                    if let Some(ref sbg) = storage_bg {
                        pass.set_bind_group(1, sbg, &[]);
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
            }
        }

        if !cleared {
            let mask_view = &self.mask.as_ref().unwrap().view;
            self.render_geometry_pass(
                device,
                encoder,
                target_view,
                mask_view,
                wgpu::LoadOp::Clear(frame.clear),
                &[],
                &[],
                &[],
                image_assets,
            );
        }

        if let Some((algo, colors)) = frame.dither {
            self.ensure_scratch(device, size);
            let scratch = self.scratch.as_ref().unwrap();
            let mask = self.mask.as_ref().unwrap();
            self.dither.encode(
                device,
                queue,
                encoder,
                target_texture,
                target_view,
                &scratch.texture,
                &scratch.view,
                &mask.view,
                size,
                algo,
                colors,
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
        let mask_tex = create_mask_texture(device, size);
        let mask_view = mask_tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.render_geometry_pass(
            device,
            encoder,
            view,
            &mask_view,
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

fn create_mask_texture(device: &wgpu::Device, size: (u32, u32)) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hipparchia-highlight-mask"),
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
