//! GPU-driven post-process dithering:
//! - Unified ordered dithering fragment pass supporting 4x4 Bayer, 128x128
//!   tileable blue noise, per-pixel `dither_for()` tags (each with its own
//!   algorithm and gray count 2..=16, or explicit `Off`), and `dither_offset()`.
//! - Floyd-Steinberg error diffusion as a single-invocation compute pass
//!   (global-only; treats highlight pixels and tagged `dither_for()` pixels as
//!   blocked so no error crosses into or out of them, followed by the ordered
//!   pass when any tagged regions are present).
//!
//! All shaders mirror [`crate::dither::apply_with_mask_tags_offset`] using
//! identical exact integer arithmetic and the same quantization palettes so GPU
//! and CPU outputs match byte for byte.

use wgpu::util::DeviceExt;

use crate::dither::{
    packed_quantization_palettes_u32, quantization_palette, DitherAlgorithm,
    FLOYD_REDISTRIBUTE_HIGHLIGHT_ERROR, PRESERVE_HIGHLIGHTS_IN_DITHER,
};
use crate::dither_blue_noise::{packed_u32_table, BLUE_NOISE_SIZE};

const GLOBAL_ALGO_NONE: u32 = 0;
const GLOBAL_ALGO_BAYER: u32 = 1;
const GLOBAL_ALGO_BLUE_NOISE: u32 = 2;
const GLOBAL_ALGO_FLOYD: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DitherUniforms {
    width: u32,
    height: u32,
    /// Global `colors - 1` (in `1..=15`) when global dithering is enabled.
    max_level: u32,
    /// Bit 0 = preserve highlights, bit 1 = redistribute Floyd error at blocked borders.
    flags: u32,
    /// 16-entry quantization palette for global Floyd packed into four `vec4<u32>`.
    palette: [[u32; 4]; 4],
    /// Ordered dither pattern X offset reduced modulo 128 (`0..128`; Bayer uses `& 3`).
    offset_x: u32,
    /// Ordered dither pattern Y offset reduced modulo 128 (`0..128`; Bayer uses `& 3`).
    offset_y: u32,
    /// Global dither mode: 0 = none, 1 = Bayer, 2 = BlueNoise, 3 = Floyd.
    global_algo: u32,
    _pad0: u32,
}

impl DitherUniforms {
    fn new(
        width: u32,
        height: u32,
        global: Option<(DitherAlgorithm, u8)>,
        offset: (i32, i32),
    ) -> Self {
        let (global_algo, colors) = match global {
            None => (GLOBAL_ALGO_NONE, 2u8),
            Some((DitherAlgorithm::Bayer, c)) => (GLOBAL_ALGO_BAYER, c.clamp(2, 16)),
            Some((DitherAlgorithm::BlueNoise, c)) => (GLOBAL_ALGO_BLUE_NOISE, c.clamp(2, 16)),
            Some((DitherAlgorithm::Floyd, c)) => (GLOBAL_ALGO_FLOYD, c.clamp(2, 16)),
        };
        let pal_u8 = quantization_palette(colors);
        let mut palette = [[0u32; 4]; 4];
        for k in 0..16 {
            palette[k >> 2][k & 3] = pal_u8[k] as u32;
        }
        let mut flags = 0u32;
        if PRESERVE_HIGHLIGHTS_IN_DITHER {
            flags |= 1;
        }
        if FLOYD_REDISTRIBUTE_HIGHLIGHT_ERROR {
            flags |= 2;
        }
        let tile = BLUE_NOISE_SIZE as i32;
        Self {
            width,
            height,
            max_level: (colors - 1) as u32,
            flags,
            palette,
            offset_x: offset.0.rem_euclid(tile) as u32,
            offset_y: offset.1.rem_euclid(tile) as u32,
            global_algo,
            _pad0: 0,
        }
    }
}

/// Static lookup tables uploaded once at renderer creation:
/// - 128x128 blue-noise threshold map (1024 `vec4<u32>` = 16384 bytes)
/// - 15 quantization palettes for `colors in 2..=16` (15 `vec4<u32>` = 240 bytes)
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct OrderedTablesUniform {
    blue_noise: [[u32; 4]; 1024],
    palettes: [[u32; 4]; 15],
}

impl OrderedTablesUniform {
    fn new() -> Self {
        let flat = packed_u32_table();
        let mut blue_noise = [[0u32; 4]; 1024];
        for (i, dst) in blue_noise.iter_mut().enumerate() {
            let base = i * 4;
            *dst = [flat[base], flat[base + 1], flat[base + 2], flat[base + 3]];
        }
        Self {
            blue_noise,
            palettes: packed_quantization_palettes_u32(),
        }
    }
}

/// Fullscreen ordered dithering fragment shader supporting per-pixel `dither_for()`
/// tags (`Bayer`, `BlueNoise`, `Off`, `Untagged`) and global ordered dithering.
const ORDERED_SHADER: &str = r#"
struct DitherUniforms {
    width: u32,
    height: u32,
    max_level: u32,
    flags: u32,
    palette: array<vec4<u32>, 4>,
    offset_x: u32,
    offset_y: u32,
    global_algo: u32,
    _pad0: u32,
};

struct OrderedTables {
    blue_noise: array<vec4<u32>, 1024>,
    palettes: array<vec4<u32>, 15>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var mask_tex: texture_2d<f32>;
@group(0) @binding(2) var tag_tex: texture_2d<f32>;
@group(0) @binding(3) var<uniform> u: DitherUniforms;
@group(0) @binding(4) var<uniform> tables: OrderedTables;

const BAYER4 = array<i32, 16>(
    0,  8,  2, 10,
    12, 4, 14,  6,
    3, 11,  1,  9,
    15, 7, 13,  5,
);

fn palette_for(max_level: u32, k: u32) -> u32 {
    let v = tables.palettes[max_level - 1u];
    var word: u32;
    switch (k >> 2u) {
        case 0u: { word = v.x; }
        case 1u: { word = v.y; }
        case 2u: { word = v.z; }
        default: { word = v.w; }
    }
    return (word >> ((k & 3u) * 8u)) & 0xffu;
}

fn blue_noise_at(x: u32, y: u32) -> i32 {
    let tx = (x + 128u - u.offset_x) & 127u;
    let ty = (y + 128u - u.offset_y) & 127u;
    let idx = (ty << 7u) | tx;
    let word_idx = idx >> 2u;
    let v = tables.blue_noise[word_idx >> 2u];
    var word: u32;
    switch (word_idx & 3u) {
        case 0u: { word = v.x; }
        case 1u: { word = v.y; }
        case 2u: { word = v.z; }
        default: { word = v.w; }
    }
    return i32((word >> ((idx & 3u) * 8u)) & 0xffu);
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, -3.0),
    );
    return vec4<f32>(pos[i], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let x = i32(pos.x);
    let y = i32(pos.y);
    let pix = vec2<i32>(x, y);
    let src = textureLoad(src_tex, pix, 0);
    let preserve_hl = (u.flags & 1u) != 0u;
    if (preserve_hl && textureLoad(mask_tex, pix, 0).r >= 0.5) {
        return src;
    }

    let tag = u32(textureLoad(tag_tex, pix, 0).r * 255.0 + 0.5);
    let kind = tag >> 4u;
    var mode: u32 = 0u;
    var max_level: u32 = u.max_level;
    if (kind == 2u) {
        mode = 1u;
        max_level = min((tag & 0xfu) + 1u, 15u);
    } else if (kind == 3u) {
        mode = 2u;
        max_level = min((tag & 0xfu) + 1u, 15u);
    } else if (tag == 1u) {
        return src;
    } else if (u.global_algo == 1u || u.global_algo == 2u) {
        mode = u.global_algo;
    } else {
        return src;
    }

    let px = i32(src.r * 255.0 + 0.5);
    let n = i32(max_level);
    var k: i32 = 0;
    if (mode == 1u) {
        let tx = (u32(x) + 4u - (u.offset_x & 3u)) & 3u;
        let ty = (u32(y) + 4u - (u.offset_y & 3u)) & 3u;
        let b = BAYER4[(ty << 2u) | tx];
        let num = 32 * px * n + 255 * (2 * b - 15) + 4080;
        if (num > 0) {
            k = min(num / 8160, n);
        }
    } else {
        let b = blue_noise_at(u32(x), u32(y));
        let num = 512 * px * n + 255 * (2 * b + 1);
        k = min(num / 130560, n);
    }
    let q = f32(palette_for(max_level, u32(k))) / 255.0;
    return vec4<f32>(q, q, q, src.a);
}
"#;

/// Single-invocation Floyd-Steinberg error-diffusion compute shader.
/// Treats both highlight pixels (`mask >= 0.5`) and per-draw tagged pixels
/// (`tag != 0`) as blocked so error never crosses into or out of them.
const FLOYD_SHADER: &str = r#"
struct DitherUniforms {
    width: u32,
    height: u32,
    max_level: u32,
    flags: u32,
    palette: array<vec4<u32>, 4>,
    offset_x: u32,
    offset_y: u32,
    global_algo: u32,
    _pad0: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var mask_tex: texture_2d<f32>;
@group(0) @binding(2) var<uniform> u: DitherUniforms;
@group(0) @binding(3) var<storage, read_write> work: array<u32>;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(5) var tag_tex: texture_2d<f32>;

fn palette_at(k: u32) -> u32 {
    let v = u.palette[k >> 2u];
    switch (k & 3u) {
        case 0u: { return v.x; }
        case 1u: { return v.y; }
        case 2u: { return v.z; }
        default: { return v.w; }
    }
}

fn diffuse_val(val: u32, err: i32, weight: i32, num_scale: i32, den: i32) -> u32 {
    let g = i32(val);
    let total = clamp(g * den + err * weight * num_scale, 0, 255 * den);
    return u32(total / den);
}

@compute @workgroup_size(1, 1, 1)
fn cs_main() {
    let w = u.width;
    let h = u.height;
    let preserve_hl = (u.flags & 1u) != 0u;
    let redistribute = (u.flags & 2u) != 0u;
    let n = i32(u.max_level);

    // Load red channel (0..=255) and blocked flag (bit 8 = highlight or tagged) into working buffer.
    for (var y: u32 = 0u; y < h; y = y + 1u) {
        for (var x: u32 = 0u; x < w; x = x + 1u) {
            let pix = vec2<i32>(i32(x), i32(y));
            let src = textureLoad(src_tex, pix, 0);
            let r_byte = u32(src.r * 255.0 + 0.5);
            let hl = preserve_hl && textureLoad(mask_tex, pix, 0).r >= 0.5;
            let tagged = u32(textureLoad(tag_tex, pix, 0).r * 255.0 + 0.5) != 0u;
            work[y * w + x] = (select(0u, 1u, hl || tagged) << 8u) | r_byte;
        }
    }

    // Raster-order Floyd-Steinberg diffusion, matching CPU apply_with_mask_tags_offset exactly.
    for (var y: u32 = 0u; y < h; y = y + 1u) {
        for (var x: u32 = 0u; x < w; x = x + 1u) {
            let i = y * w + x;
            let pix = vec2<i32>(i32(x), i32(y));
            let entry = work[i];
            if ((entry >> 8u) != 0u) {
                textureStore(out_tex, pix, textureLoad(src_tex, pix, 0));
                continue;
            }
            let old = i32(entry & 0xffu);
            let k = clamp((old * n + 127) / 255, 0, n);
            let new_u = palette_at(u32(k));
            let err = old - i32(new_u);
            work[i] = new_u;

            let a = textureLoad(src_tex, pix, 0).a;
            let g_out = f32(new_u) / 255.0;
            textureStore(out_tex, pix, vec4<f32>(g_out, g_out, g_out, a));

            let right_in = (x + 1u) < w;
            let bl_in = (y + 1u) < h && x > 0u;
            let down_in = (y + 1u) < h;
            let br_in = (y + 1u) < h && (x + 1u) < w;

            var right_g = false;
            if (right_in) {
                right_g = (work[i + 1u] >> 8u) == 0u;
            }
            var bl_g = false;
            if (bl_in) {
                bl_g = (work[i + w - 1u] >> 8u) == 0u;
            }
            var down_g = false;
            if (down_in) {
                down_g = (work[i + w] >> 8u) == 0u;
            }
            var br_g = false;
            if (br_in) {
                br_g = (work[i + w + 1u] >> 8u) == 0u;
            }

            let in_bounds_w = select(0, 7, right_in)
                + select(0, 3, bl_in)
                + select(0, 5, down_in)
                + select(0, 1, br_in);
            let gray_w = select(0, 7, right_g)
                + select(0, 3, bl_g)
                + select(0, 5, down_g)
                + select(0, 1, br_g);

            if (gray_w == 0) {
                continue;
            }

            var num_scale: i32 = 1;
            var den: i32 = 16;
            if (redistribute && gray_w != in_bounds_w) {
                num_scale = in_bounds_w;
                den = 16 * gray_w;
            }

            if (right_g) {
                work[i + 1u] = diffuse_val(work[i + 1u] & 0xffu, err, 7, num_scale, den);
            }
            if (bl_g) {
                work[i + w - 1u] = diffuse_val(work[i + w - 1u] & 0xffu, err, 3, num_scale, den);
            }
            if (down_g) {
                work[i + w] = diffuse_val(work[i + w] & 0xffu, err, 5, num_scale, den);
            }
            if (br_g) {
                work[i + w + 1u] = diffuse_val(work[i + w + 1u] & 0xffu, err, 1, num_scale, den);
            }
        }
    }
}
"#;

struct FloydResources {
    work_buffer: wgpu::Buffer,
    out_texture: wgpu::Texture,
    out_view: wgpu::TextureView,
    size: (u32, u32),
}

pub(crate) struct GpuDither {
    uniform_buffer: wgpu::Buffer,
    ordered_tables_buffer: wgpu::Buffer,
    ordered_layout: wgpu::BindGroupLayout,
    ordered_pipeline: wgpu::RenderPipeline,
    floyd_layout: wgpu::BindGroupLayout,
    floyd_pipeline: wgpu::ComputePipeline,
    floyd_res: Option<FloydResources>,
}

impl GpuDither {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hipparchia-dither-uniforms"),
            size: std::mem::size_of::<DitherUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ordered_tables = OrderedTablesUniform::new();
        let ordered_tables_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hipparchia-dither-ordered-tables"),
            contents: bytemuck::bytes_of(&ordered_tables),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        // --- Unified ordered dithering fragment pass (Bayer, BlueNoise, per-pixel tags) ---
        let ordered_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hipparchia-dither-ordered-shader"),
            source: wgpu::ShaderSource::Wgsl(ORDERED_SHADER.into()),
        });
        let ordered_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hipparchia-dither-ordered-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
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
        let ordered_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hipparchia-dither-ordered-pipeline-layout"),
                bind_group_layouts: &[&ordered_layout],
                push_constant_ranges: &[],
            });
        let ordered_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hipparchia-dither-ordered-pipeline"),
            layout: Some(&ordered_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &ordered_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &ordered_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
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

        // --- Floyd-Steinberg compute pass ---
        let floyd_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hipparchia-dither-floyd-shader"),
            source: wgpu::ShaderSource::Wgsl(FLOYD_SHADER.into()),
        });
        let floyd_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hipparchia-dither-floyd-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let floyd_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hipparchia-dither-floyd-pipeline-layout"),
                bind_group_layouts: &[&floyd_layout],
                push_constant_ranges: &[],
            });
        let floyd_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hipparchia-dither-floyd-pipeline"),
            layout: Some(&floyd_pipeline_layout),
            module: &floyd_shader,
            entry_point: Some("cs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            uniform_buffer,
            ordered_tables_buffer,
            ordered_layout,
            ordered_pipeline,
            floyd_layout,
            floyd_pipeline,
            floyd_res: None,
        }
    }

    fn ensure_floyd_resources(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let needs_new = self
            .floyd_res
            .as_ref()
            .map(|r| r.size != size)
            .unwrap_or(true);
        if needs_new {
            let w = size.0.max(1);
            let h = size.1.max(1);
            let work_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hipparchia-dither-floyd-work"),
                size: (w as u64) * (h as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let out_texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("hipparchia-dither-floyd-out"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let out_view = out_texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.floyd_res = Some(FloydResources {
                work_buffer,
                out_texture,
                out_view,
                size,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ordered_pass(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target_texture: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        scratch_texture: &wgpu::Texture,
        scratch_view: &wgpu::TextureView,
        mask_view: &wgpu::TextureView,
        tag_view: &wgpu::TextureView,
        size: (u32, u32),
    ) {
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: target_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: scratch_texture,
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
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hipparchia-dither-ordered-bind-group"),
            layout: &self.ordered_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(scratch_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(tag_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.ordered_tables_buffer.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("hipparchia-dither-ordered-pass"),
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
        pass.set_pipeline(&self.ordered_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Encode the GPU dithering pass(es) into `encoder`, updating `target_texture`
    /// in place. `scratch_texture`/`scratch_view` is used by the ordered pass as
    /// the read-only copy of `target_texture`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_texture: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        scratch_texture: &wgpu::Texture,
        scratch_view: &wgpu::TextureView,
        mask_view: &wgpu::TextureView,
        tag_view: &wgpu::TextureView,
        size: (u32, u32),
        global: Option<(DitherAlgorithm, u8)>,
        has_dither_tags: bool,
        offset: (i32, i32),
    ) {
        if size.0 == 0 || size.1 == 0 || (global.is_none() && !has_dither_tags) {
            return;
        }
        let uniforms = DitherUniforms::new(size.0, size.1, global, offset);
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        if matches!(global, Some((DitherAlgorithm::Floyd, _))) {
            self.ensure_floyd_resources(device, size);
            let floyd = self.floyd_res.as_ref().unwrap();
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hipparchia-dither-floyd-bind-group"),
                layout: &self.floyd_layout,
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
                        resource: self.uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: floyd.work_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&floyd.out_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(tag_view),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("hipparchia-dither-floyd-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.floyd_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &floyd.out_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: target_texture,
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
            if has_dither_tags {
                self.encode_ordered_pass(
                    device,
                    encoder,
                    target_texture,
                    target_view,
                    scratch_texture,
                    scratch_view,
                    mask_view,
                    tag_view,
                    size,
                );
            }
        } else {
            self.encode_ordered_pass(
                device,
                encoder,
                target_texture,
                target_view,
                scratch_texture,
                scratch_view,
                mask_view,
                tag_view,
                size,
            );
        }
    }
}
