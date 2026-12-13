---
category: "GPU"
example_gif: "/gifs/ref/render_shader.gif"
title: "RenderShader"
description: "Compile a custom WGSL vertex and fragment shader drawn with points, lines, triangles, or sized quads in 2D canvas pixels or 3D clip space."
---

A `RenderShader` runs custom WGSL `vertex` and `fragment` stages in a single
object. You write `fn vertex(index: u32, instance: u32) -> Vertex` and
`fn fragment(...) -> vec4f`, with an optional `struct Varyings { ... }` to pass
data between stages. Vertex positions are in canvas pixels (origin `(0, 0)`
top-left, Y growing down — the same coordinate space as `circle()` and
`mouse_x()`).

```rust
use hipparchia::prelude::*;

#[derive(Default)]
struct OrbitField {
    points: RenderShader,
}

impl Sketch for OrbitField {
    fn setup(&mut self) {
        size(128, 128);
        zoom(4.0);
        dur(60);

        self.points = RenderShader::new(r#"
            struct Varyings {
                bright: f32,
            }

            fn vertex(index: u32, instance: u32) -> Vertex {
                let seed = hash12(f32(instance) * 1.37);
                let radius = 8.0 + seed.x * 50.0;
                let angle = seed.y * 6.2831853 + u.progress * 6.2831853;
                let pos = u.resolution * 0.5 + vec2f(cos(angle), sin(angle)) * radius;
                return Vertex(pos, Varyings(0.3 + 0.7 * (1.0 - seed.x)));
            }

            fn fragment(v: Varyings) -> vec4f {
                return vec4f(vec3f(v.bright), 1.0);
            }
        "#);
    }

    fn draw(&mut self) {
        background(6);
        draw_points_instanced(&self.points, 1, 1024);
    }
}

sketch!(OrbitField);
```

## Rust API

| Function / Method | Signature | Description |
|---|---|---|
| `RenderShader::new` | `RenderShader::new(source: impl Into<String>) -> RenderShader` | Compile and validate WGSL source defining `vertex` and `fragment`. |
| `RenderShader::default` | `RenderShader::default() -> RenderShader` | Empty placeholder for `#[derive(Default)]` sketch fields initialized in `setup`. |
| `.uniform` | `.uniform(name, value) -> Self` | Builder method to declare a custom uniform (`f32`, `[f32; 2]`, `[f32; 4]`, any `Float*`/`Matrix*`, or `&Texture`) exposed as `u.<name>` (or `<name>` + `<name>_sampler` for textures). |
| `.set` | `.set(&mut self, name, value)` | Update a declared custom uniform's value or rebind a declared texture. |
| `.buffer` | `.buffer(name, &buf) -> Self` | Bind a GPU [`Buffer`](../buffer/) read-only (`var<storage, read> <name>: array<T>`) with automatic vertex/fragment stage visibility. |
| `.set_buffer` | `.set_buffer(&mut self, name, &buf)` | Swap a bound buffer to another `Buffer` of the same element type without recompiling. |
| `.highlight` | `.highlight(HighlightColor::X) -> Self` | Output covered fragments in the sketch's locked spot highlight color (ignoring grey value). |
| `draw_points` | `draw_points(&shader, count)` | Draw `count` 1x1 pixel points. |
| `draw_lines` | `draw_lines(&shader, vertex_count)` | Draw line segments (`2` vertices per line). |
| `draw_triangles` | `draw_triangles(&shader, vertex_count)` | Draw triangles (`3` vertices per triangle). |
| `draw_quads` | `draw_quads(&shader, count, size)` | Expand each vertex into a `size × size` pixel square centered on the vertex. |
| `draw_points_instanced` | `draw_points_instanced(&shader, vertex_count, instances)` | Draw instanced points (`vertex(index, instance)`). |
| `draw_lines_instanced` | `draw_lines_instanced(&shader, vertex_count, instances)` | Draw instanced line segments. |
| `draw_triangles_instanced` | `draw_triangles_instanced(&shader, vertex_count, instances)` | Draw instanced triangles (e.g. `6` vertices per sized quad). |
| `draw_quads_instanced` | `draw_quads_instanced(&shader, vertex_count, instances, size)` | Instanced sized-quad draw expanding each vertex into a `size × size` pixel square. |

## Varyings, uniforms & output

- **With `struct Varyings`**: Return `Vertex(pos, Varyings(...))` from `vertex`
  and take `fn fragment(v: Varyings) -> vec4f`. Up to 8 scalar/vector fields
  (`f32`, `i32`, `u32`, `vec2f/3f/4f`, `vec2i/3i/4i`, `vec2u/3u/4u`); integer
  fields automatically receive `@interpolate(flat)`.
- **Without `struct Varyings`**: Return `Vertex(pos)` from `vertex` and write
  `fn fragment() -> vec4f`.
- **Uniforms & helpers**: Receives the same built-in `u` struct (`u.resolution`,
  `u.mouse`, `u.time`, `u.frame`, `u.mouse_pressed`, `u.progress`) and shared
  noise/hash/SDF/math helpers as [PixelShader](../pixel_shader/). `canvas(uv)`
  is not available in `RenderShader`.
- **Blending, greyscale, highlight & dithering**: Output RGB is converted to
  128-level Rec. 601 greyscale and alpha-blended onto the canvas. Opaque
  fragments clear any underlying `highlight()` mask; transparent fragments leave
  it intact. With `.highlight(HighlightColor::X)`, covered pixels become
  highlight pixels at the fragment's alpha coverage (ignoring the RGB grey
  value) using the sketch's locked spot color. `dither()` and subsequent
  `draw_shader()` calls apply automatically.
- **3D clip-space mode & depth buffer**: Returning `Vertex(vec4f clip_pos)` or
  `Vertex(vec4f clip_pos, Varyings(...))` instead of a 2D `vec2f` position is
  detected automatically as 3D clip-space mode. Pass your own model, view, and
  projection [`Matrix4`](../matrix4/) uniforms and multiply in WGSL (`u.proj *
  u.view * u.model * vec4f(pos, 1.0)`). Clip-space coordinates follow WebGPU
  conventions: X in `[-1, 1]` left-to-right, Y in `[-1, 1]` bottom-to-top, and Z
  in `[0, 1]` near-to-far.
  - Clip-space draws use a `Depth32Float` depth buffer with `LessEqual` depth
    testing and depth writes enabled. Depth is cleared to `1.0` automatically at
    the start of each frame and on mid-frame `background()` calls; call
    [`clear_depth()`](../clear_depth/) to clear it mid-frame between 3D layers.
  - **Interaction with 2D drawing & highlight**: Regular 2D shapes (`rect`,
    `circle`, `image`), canvas-pixel `RenderShader`s, `PixelShader`s, and
    `texture_to_canvas` do **not** read or write the depth buffer. Everything
    still executes in exact call order: 2D shapes drawn before a 3D draw form a
    backdrop, and 2D shapes drawn after land cleanly on top as an overlay.
    Clip-space shaders write to the same color + highlight mask targets as 2D
    `RenderShader`s (passing depth fragments update color, highlight mask, and
    depth; `discard;` skips all three).
  - Clip-mode draws enforce the exact same vertex/instance/pass caps as
    canvas-pixel mode (`65,536` vertices, `65,536` instances, `262,144`
    `vertex_count * instance_count` per draw, `1,048,576` vertices per frame,
    `64` GPU passes per frame).
- **Textures**: Bind up to 4 [`Texture`](../texture/)s with
  `.uniform("name", &tex)` and swap per frame with `.set("name", &tex)`. Stage
  visibility (vertex and/or fragment) is derived automatically from WGSL usage.
- **CPU fallback**: In browsers without WebGPU, `RenderShader` draws are skipped
  and a single notice is logged once.

See [Shaders overview](../shaders/) and [WGSL contract](../wgsl_contract/) for
all binding rules, 3D clip-space details, helper libraries, and caps.
