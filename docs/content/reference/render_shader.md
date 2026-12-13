---
category: "Post-processing"
title: "RenderShader"
description: "Compile a custom WGSL vertex and fragment shader drawn with points, lines, or triangles in canvas-pixel coordinates."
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
| `.uniform` | `.uniform(name, value) -> Self` | Builder method to declare a custom uniform (`f32`, `[f32; 2]`, `[f32; 4]`, or any `Float*`/`Matrix*` value type) exposed as `u.<name>`. |
| `.set` | `.set(&mut self, name, value)` | Update a declared custom uniform's value. |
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
- **CPU fallback**: In browsers without WebGPU, `RenderShader` draws are skipped
  and a single notice is logged once.
