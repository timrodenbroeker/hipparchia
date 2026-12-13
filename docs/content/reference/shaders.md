---
category: "Post-processing"
title: "Shaders overview"
description: "How PixelShader, RenderShader, ComputeShader, Buffer, and Texture fit together in Hipparchia."
---

Hipparchia provides three programmable WGSL shader containers — [`PixelShader`](../pixel_shader/),
[`RenderShader`](../render_shader/), and [`ComputeShader`](../compute_shader/) — backed by two
host-owned GPU resource types: [`Buffer`](../buffer/) and [`Texture`](../texture/).

All three shader types share the same built-in uniform block `u`, custom `.uniform(...)` /
`.set(...)` values ([`UniformValue`](../uniform_value/)), texture helpers (`tex_*`), and
math/noise/hash/SDF helper library, while enforcing Hipparchia's 128-level greyscale + single
spot [`HighlightColor`](../highlight_color/) aesthetic.

## Choosing a shader stage

| Stage | Purpose | WGSL entry point | Draw / run call | Bundled example |
|---|---|---|---|---|
| [`PixelShader`](../pixel_shader/) | Fullscreen post-processing over the current canvas (with `canvas(uv)` sampling) | `fn shade(uv: vec2f, color: vec4f) -> vec4f` | [`draw_shader`](../draw_shader/) | `examples/pixel_shader.rs` |
| [`RenderShader`](../render_shader/) (2D) | Custom vertex + fragment geometry in canvas-pixel coordinates | `fn vertex(index: u32, instance: u32) -> Vertex` + `fn fragment([v: Varyings]) -> vec4f` | [`draw_points`](../draw_points/), [`draw_lines`](../draw_lines/), [`draw_triangles`](../draw_triangles/), [`draw_quads`](../draw_quads/) (+ `_instanced`) | `examples/render_shader.rs` |
| [`RenderShader`](../render_shader/) (3D) | Clip-space 3D meshes with automatic `Depth32Float` depth buffer | Return `Vertex(vec4f clip_pos, ...)` from `vertex` | Same `draw_*` calls + [`clear_depth`](../clear_depth/) | `examples/spinning_cube.rs` |
| [`ComputeShader`](../compute_shader/) | GPU-side simulations updating [`Buffer`](../buffer/)s and [`Texture`](../texture/)s with zero CPU readback | `fn main(id: vec3u)` | [`dispatch`](../dispatch/), [`dispatch_2d`](../dispatch_2d/), [`dispatch_3d`](../dispatch_3d/) | `examples/compute_particles.rs`, `examples/feedback_trails.rs` |

## GPU resources & data flow

- **[`Buffer`](../buffer/)**: Typed GPU storage array storing high-level value types
  ([`Float`](../float/), [`Float2`](../float2/)/`Vec2`, [`Float3`](../float3/)/`Vec3`,
  [`Float4`](../float4/)/`Vec4`, [`Matrix2`](../matrix2/)/`Float2x2`,
  [`Matrix3`](../matrix3/)/`Float3x3`, [`Matrix4`](../matrix4/)/`Float4x4`). Update buffers
  on the GPU in a `ComputeShader` (`.buffer` / `.buffer_read`), then read them directly in a
  `RenderShader` (`.buffer`) — no GPU-to-CPU readback. Swap bindings without recompiling via
  `.set_buffer`.
- **[`Texture`](../texture/)**: 2D GPU image carrying 128-level grey values, per-pixel
  highlight flags, and alpha. Create one with `Texture::new(w, h)`, `Texture::from_image(path)`,
  or canvas snapshots ([`canvas_to_texture`](../canvas_to_texture/) /
  [`canvas_to_texture_new`](../canvas_to_texture_new/)). Bind read-only to any shader via
  `.uniform(name, &tex)` (or `.texture_read`), or read-write on a `ComputeShader` via
  `.texture(name, &tex)` with `write_<name>(coord, gray, highlighted)`, then copy back onto the
  canvas with [`texture_to_canvas`](../texture_to_canvas/).

## Frame order, determinism & fallback

- **Exact call order**: Shapes (`rect`, `circle`, `image`), `RenderShader` draws,
  `PixelShader` passes, `ComputeShader` dispatches, `Buffer::write`, `canvas_to_texture`,
  `texture_to_canvas`, and `clear_depth` execute in the exact order they are called. Compute
  dispatches called in `setup()` run once before frame 1 (ideal for deterministic GPU
  initialization with `hash12`..`hash33`).
- **Greyscale, highlight & dithering**: `RenderShader` and `PixelShader` output is quantized to
  128 grey levels (Rec. 601 luminance). Use `RenderShader::highlight(HighlightColor::X)` or
  `write_<name>(coord, gray, true)` to write into the highlight layer. [`dither`](../dither/)
  runs at the end of the frame on the final canvas and preserves highlight pixels.
- **Deterministic GIF export**: `u.time` and `u.progress` are deterministic during GIF export.
  For reproducible GPU simulations across live preview and GIF export, seed initial state with
  WGSL hash helpers (`hash12` etc.) in `setup()`, step with a fixed `dt` or `u.progress`, and
  use ping-pong buffers/textures instead of concurrent read-write indexing.
- **CPU fallback**: In browsers without WebGPU, shaders and GPU texture operations are skipped
  with a single notice while 2D drawing continues normally.

See the [WGSL contract](../wgsl_contract/) for entry-point wrapping, binding rules, 3D
clip-space conventions, and all resource limits.
