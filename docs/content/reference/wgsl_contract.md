---
category: "Post-processing"
title: "WGSL contract"
description: "Entry-point wrapping, uniform and binding rules, 3D clip-space depth conventions, and limits for Hipparchia WGSL shaders."
---

Hipparchia wraps user WGSL source automatically so sketches stay concise and portable across
desktop and WebGPU browsers. Do **not** write `@vertex`, `@fragment`, `@compute`,
`@workgroup_size`, `@group`, or `@binding` attributes — Hipparchia generates all entry points
and resource bindings for you and maps `naga` validation errors back to your own line and
column numbers.

See [Shaders overview](../shaders/) for a high-level comparison of the three shader types.

## Entry points & wrappers

### `PixelShader`

Write `fn shade(uv: vec2f, color: vec4f) -> vec4f`:

- `uv` is normalized canvas coordinates (`(0, 0)` top-left to `(1, 1)` bottom-right).
- `color` is the current canvas pixel at `uv`.
- `canvas(uv: vec2f) -> vec4f` samples the current canvas anywhere (safe in non-uniform branches) and is available **only** in `PixelShader`.
- Highlight pixels already on the canvas are preserved unchanged.

### `RenderShader`

Write `fn vertex(index: u32, instance: u32) -> Vertex` and `fn fragment(...) -> vec4f`:

- **With `struct Varyings { ... }`**: Hipparchia defines `struct Vertex { pos: vec2f /* or vec4f */, varyings: Varyings }` and flattens each varying field into inter-stage locations automatically. Return `Vertex(pos, Varyings(...))` and write `fn fragment(v: Varyings) -> vec4f`.
  - Allowed varying field types: `f32`, `i32`, `u32`, `vec2f`/`vec3f`/`vec4f`, `vec2i`/`vec3i`/`vec4i`, `vec2u`/`vec3u`/`vec4u` (up to **8** fields).
  - Integer varying fields automatically receive `@interpolate(flat)`.
- **Without `struct Varyings`**: Hipparchia defines `struct Vertex { pos: vec2f /* or vec4f */ }`. Return `Vertex(pos)` and write `fn fragment() -> vec4f`.
- **2D canvas-pixel mode (default)**: Return a `vec2f` pixel position where `(0, 0)` is top-left and `(u.resolution.x, u.resolution.y)` is bottom-right (Y grows down).
- **Sized quads (`draw_quads` / `draw_quads_instanced`)**: Expands each vertex returned by `vertex` into a `quad_size × quad_size` pixel square centered on the vertex, copying its `Varyings` to all four corners.
- **Greyscale & highlight**: Fragment RGB is converted to 128-level Rec. 601 greyscale and alpha-blended onto the canvas. Calling `.highlight(HighlightColor::X)` on the `RenderShader` outputs covered fragments into the sketch's locked highlight layer using fragment alpha.

### `ComputeShader`

Write a plain `fn main(id: vec3u)`:

- Hipparchia generates three `@compute` entry points automatically: `(64, 1, 1)` for [`dispatch`](../dispatch/), `(8, 8, 1)` for [`dispatch_2d`](../dispatch_2d/), and `(4, 4, 4)` for [`dispatch_3d`](../dispatch_3d/).
- An automatic bounds guard exits early whenever `id` exceeds the dispatched invocation count, so `dispatch(&cs, count)` always takes **invocation count** (not workgroup count).
- `var<workgroup>`, `workgroupBarrier` / `storageBarrier`, and `atomic<...>` are not supported and are rejected during validation.

## Built-in uniforms (`u`) & custom uniforms

Every shader receives `@group(0)` uniform block `u`:

| Field | WGSL type | Meaning |
|---|---|---|
| `u.resolution` | `vec2f` | Canvas width and height in pixels |
| `u.mouse` | `vec2f` | Cursor `(x, y)` in canvas pixels (`(0, 0)` in headless/GIF export) |
| `u.time` | `f32` | Elapsed seconds (deterministic `(frame - 1) / fps` during GIF/headless export) |
| `u.frame` | `f32` | 1-based frame counter (`0.0` during `setup()`) |
| `u.mouse_pressed` | `f32` | `1.0` while a mouse button is held down, `0.0` otherwise |
| `u.progress` | `f32` | Normalized loop progress in `[0.0, 1.0)` over `dur()` frames, else `0.0` |

Custom numeric and matrix uniforms declared with `.uniform(name, value)` are appended to `u` as
`u.<name>` and updated with `.set(name, value)`. See [`UniformValue`](../uniform_value/) for
every supported Rust-to-WGSL type mapping.

## Binding rules (buffers & textures)

User resources live in `@group(1)` and are declared automatically in WGSL — never write
`@group` or `@binding` yourself.

### Storage buffers

| Shader | Builder method | WGSL declaration | Access & visibility |
|---|---|---|---|
| `RenderShader` | `.buffer(name, &buf)` | `var<storage, read> <name>: array<T>;` | Read-only; vertex and/or fragment visibility derived automatically from WGSL usage |
| `ComputeShader` | `.buffer(name, &buf)` | `var<storage, read_write> <name>: array<T>;` | Read-write in compute |
| `ComputeShader` | `.buffer_read(name, &buf)` | `var<storage, read> <name>: array<T>;` | Read-only in compute |

- Swap any bound buffer to another [`Buffer`](../buffer/) of the same element type without recompiling via `.set_buffer(name, &buf)`.
- On a single `ComputeShader`, the same `Buffer` cannot be bound twice if either binding is writable (use two buffers and `.set_buffer` for ping-pong simulations).
- Element types follow WGSL storage-buffer layout automatically (`Float3` occupies 16 bytes; `Matrix3` columns are 16-byte aligned).

### Textures

| Shader | Builder method | WGSL names exposed | Access |
|---|---|---|---|
| Any shader | `.uniform(name, &tex)` | `name: texture_2d<f32>`, `name_sampler: sampler` | Read-only; rebind with `.set(name, &tex)` |
| `ComputeShader` | `.texture_read(name, &tex)` | `name: texture_2d<f32>`, `name_sampler: sampler` | Read-only; rebind with `.set_texture(name, &tex)` |
| `ComputeShader` | `.texture(name, &tex)` | `name: texture_2d<f32>`, `name_sampler: sampler`, `fn write_<name>(coord: vec2u, gray: f32, highlighted: bool)` | Reads see the pre-dispatch snapshot; `write_<name>` writes quantized 128-level grey + highlight to the output texture |

- On `RenderShader`, texture stage visibility (vertex and/or fragment) is derived automatically from WGSL usage.
- On a single `ComputeShader`, the same `Texture` cannot be bound twice if either binding is writable.
- `ComputeShader` never writes directly to the canvas; write into a `Texture` and copy it onto the canvas with [`texture_to_canvas`](../texture_to_canvas/).

### Reserved names & helper collisions

- Identifiers starting with `_hp_` are reserved for Hipparchia's internal wrapper.
- Uniform names cannot collide with built-in `u.*` fields (`resolution`, `mouse`, `time`, `frame`, `mouse_pressed`, `progress`).
- Buffer and texture names cannot collide with `u`, `Vertex`, `Varyings`, `vertex`, `fragment`, `main`, `shade`, each other, or any built-in helper name (or `write_<name>` / `<name>_sampler` / `<name>_out`).
- Defining a top-level `fn` with the same name as a built-in WGSL helper (or redefining `struct Vertex` in `RenderShader`) is rejected with a clear diagnostic.

## 3D clip-space & depth rules

Returning a `vec4f` clip-space position (`Vertex(clip_pos)` or `Vertex(clip_pos, Varyings(...))`)
from `RenderShader::vertex` switches that shader into 3D clip-space mode automatically:

- **Coordinate conventions (WebGPU)**: X in `[-1, 1]` left-to-right, Y in `[-1, 1]` bottom-to-top, and Z in `[0, 1]` near-to-far (note: unlike OpenGL's `[-1, 1]` Z range).
- **Depth buffer**: Clip-space draws automatically attach a `Depth32Float` depth buffer with `LessEqual` depth testing and depth writes enabled.
- **Clearing depth**: Depth is cleared to `1.0` automatically at the start of every frame and on every mid-frame `background()` call. Call [`clear_depth()`](../clear_depth/) to clear depth mid-frame between stacked 3D layers.
- **2D / 3D / highlight interaction**: 2D shapes (`rect`, `circle`, `image`), 2D canvas-pixel `RenderShader`s, `PixelShader`s, and `texture_to_canvas` do not read or write the depth buffer. Everything executes in exact call order: 2D drawn before 3D forms a backdrop, and 2D drawn after lands on top as an overlay. Passing 3D fragments update color, highlight mask, and depth; `discard;` skips all three.

## Shared WGSL helper library

Every shader automatically includes the built-in helper library — texture helpers (`tex_sample`,
`tex_load`, `tex_gray`, `tex_is_highlight`, `tex_alpha`, `tex_size`, `tex_pixel`), deterministic
hashes (`hash11`..`hash33`), noise (`simplex2d/3d/4d`, `perlin2d/3d`, `value_noise2d/3d`,
`worley2d/3d`), fractals & seamless loops (`fbm2d/3d`, `ridged2d`, `turbulence2d`,
`domain_warp2d`, `simplex_loop2d`, `fbm_loop2d`), 2D SDF shapes/booleans/space ops (`sdf_*`),
and math/easing helpers (`remap`, `rotate2d`, `to_polar`, `from_polar`, `pingpong`, `luminance`,
`ease_*`). Only `canvas(uv)` is restricted to `PixelShader`. See the full helper table in
[`PixelShader`](../pixel_shader/#built-in-wgsl-helper-library).

## Resource limits & safety caps

Exceeding any limit logs a diagnostic once and skips the call (or returns an empty handle)
without crashing:

| Resource / Operation | Cap |
|---|---|
| WGSL source length (wasm guest) | `64 KiB` |
| Custom uniforms per shader | `64` |
| `Varyings` fields per `RenderShader` | `8` |
| Buffers bound per shader | `4` |
| Textures bound per shader | `4` |
| GPU shader / compute passes per frame | `64` |
| `vertex_count` per `RenderShader` draw | `65,536` |
| `instance_count` per `RenderShader` draw | `65,536` |
| `vertex_count * instance_count` per draw | `262,144` |
| Total vertex invocations per frame | `1,048,576` |
| Compute invocations per dispatch (`x * y * z`) | `262,144` |
| Total compute invocations per frame | `1,048,576` |
| Single `Buffer` size | `4 MiB` |
| Total `Buffer` bytes per sketch | `16 MiB` |
| Total `Buffer` count per sketch | `32` |
| Single `Texture` dimensions | `512 × 512` px |
| Total `Texture` count per sketch | `16` |
