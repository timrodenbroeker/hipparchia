---
category: "GPU"
example_gif: "/gifs/ref/texture.gif"
title: "Texture"
description: "Host-owned 2D GPU texture carrying 128-level grey values, highlight flags, and alpha for use in shaders."
---

A `Texture` stores a 2D image on the GPU containing both Hipparchia's 128-level
greyscale picture and a per-pixel highlight flag (plus alpha for loaded images).
Create one from an image file (`Texture::from_image`), as a blank canvas for a
[`ComputeShader`](../compute_shader/) (`Texture::new`), or from a canvas
snapshot ([`canvas_to_texture`](../canvas_to_texture/) /
[`canvas_to_texture_new`](../canvas_to_texture_new/)).

```rust
use hipparchia::prelude::*;

let photo = Texture::from_image("examples/img/hipparchia.png").linear().repeat();
let work = Texture::new(128, 128);
let snap = canvas_to_texture();
```

## Rust API

| Function / Method | Signature | Description |
|---|---|---|
| `Texture::new` | `Texture::new(width: u32, height: u32) -> Texture` | Allocate a blank opaque-black GPU texture (`1..=512` per side). |
| `Texture::from_image` | `Texture::from_image(path: &str) -> Texture` | Create a GPU texture from an image file converted to 128-level greyscale (alpha preserved). |
| `Texture::default` | `Texture::default() -> Texture` | Empty placeholder (`width() == 0`, `height() == 0`) for `#[derive(Default)]` sketch structs. |
| `.linear` | `.linear(self) -> Self` | Sample with linear filtering instead of default nearest-neighbor. |
| `.nearest` | `.nearest(self) -> Self` | Sample with nearest-neighbor filtering (default; keeps crisp pixel edges). |
| `.repeat` | `.repeat(self) -> Self` | Tile UVs outside `[0, 1]` instead of clamping. |
| `.clamp` | `.clamp(self) -> Self` | Clamp UVs outside `[0, 1]` to the edge (default). |
| `.width` | `.width(&self) -> u32` | Texture width in pixels (`0` when empty). |
| `.height` | `.height(&self) -> u32` | Texture height in pixels (`0` when empty). |
| `.is_empty` | `.is_empty(&self) -> bool` | Whether this handle is an empty placeholder. |

## Using in WGSL

Pass a texture to any shader (`PixelShader`, `RenderShader`, or `ComputeShader`)
with `.uniform("name", &tex)` and update it per frame with `.set("name", &tex)`.
Inside WGSL, Hipparchia exposes `name: texture_2d<f32>` and
`name_sampler: sampler`, along with built-in texture helpers:

- `tex_sample(name, name_sampler, uv) -> vec4f` — sample at normalized UV `(0..1, 0..1)` with the texture's filter and wrap mode (safe in vertex, fragment, and compute stages).
- `tex_load(name, coord: vec2u) -> vec4f` — load one texel at integer pixel coordinates (bounds-clamped).
- `tex_gray(texel: vec4f) -> f32` — extract the 128-level grey value in `[0.0, 1.0]`.
- `tex_is_highlight(texel: vec4f) -> bool` — return `true` if the texel is in the highlight layer.
- `tex_alpha(texel: vec4f) -> f32` — extract the alpha value in `[0.0, 1.0]`.
- `tex_size(name) -> vec2f` — return texture dimensions `(width, height)` in pixels.
- `tex_pixel(gray: f32, highlighted: bool) -> vec4f` — pack a 128-level grey value and highlight flag.

On a `ComputeShader`, bind a texture read-write with `.texture("name", &tex)`
and write pixels with `write_name(id.xy, gray, highlighted)`, then copy the
result onto the canvas with [`texture_to_canvas`](../texture_to_canvas/).

## Lifetime & limits

- Textures are owned lazily by the sketch context, freed automatically on
  restart/loop/recompile, and isolated during GIF export.
- Caps: up to `512 × 512` pixels per texture, `16` textures per sketch, and `4`
  textures bound per shader. Exceeding a cap logs once and skips the call.
- On the CPU software fallback (browsers without WebGPU), GPU texture operations
  and shaders are skipped with a single notice.
