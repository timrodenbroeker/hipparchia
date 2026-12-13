---
category: "GPU"
example_gif: "/gifs/ref/pixel_shader.gif"
title: "PixelShader"
description: "Compile a WGSL fragment shader to process the current canvas framebuffer with automatic built-in uniforms, custom uniforms, canvas sampling, and a built-in WGSL helper library."
---

A `PixelShader` runs a custom WGSL fragment function over everything drawn so
far in the current frame. You write only `fn shade(uv: vec2f, color: vec4f) -> vec4f`
(plus any helper functions you like); Hipparchia wraps it with the fullscreen
pass, texture bindings, the uniform block `u`, the `canvas(uv)` sampler, and
the built-in helper library.

```rust
use hipparchia::prelude::*;

#[derive(Default)]
struct Vignette {
    shader: PixelShader,
}

impl Sketch for Vignette {
    fn setup(&mut self) {
        size(128, 128);
        self.shader = PixelShader::new(r#"
            fn shade(uv: vec2f, color: vec4f) -> vec4f {
                let m = u.mouse / u.resolution;
                let d = distance(uv, m);
                return color * smoothstep(u.radius, 0.0, d) + 0.1 * sin(u.time);
            }
        "#).uniform("radius", 0.4);
    }

    fn draw(&mut self) {
        background(100);
        fill(127);
        circle(64.0, 64.0, 48.0);

        self.shader.set("radius", 0.25 + 0.1 * sin(time() * 90.0));
        draw_shader(&self.shader);
    }
}

sketch!(Vignette);
```

## Rust API

| Function / Method | Signature | Description |
|---|---|---|
| `PixelShader::new` | `PixelShader::new(source: impl Into<String>) -> PixelShader` | Compile and validate WGSL source defining `fn shade(uv: vec2f, color: vec4f) -> vec4f`. |
| `PixelShader::default` | `PixelShader::default() -> PixelShader` | Empty pass-through placeholder (handy for `#[derive(Default)]` sketch fields initialized in `setup`). |
| `.uniform` | `.uniform(name, value) -> Self` | Builder method to declare a custom uniform (`f32`, `[f32; 2]`, `[f32; 4]`, `Float*`, `Matrix*`, or `&Texture`); numeric/matrix values are exposed as `u.<name>`, textures as `<name>` + `<name>_sampler`. |
| `.set` | `.set(&mut self, name, value)` | Update a declared custom uniform's value or rebind a declared `&Texture`. |
| `draw_shader` | `draw_shader(&shader)` | Apply `shader` to everything drawn so far in the current frame. Shapes drawn afterwards land on top; multiple calls chain in order. |
| `time` | `time() -> f32` | Elapsed sketch time in seconds (matches `u.time`). |
| `progress` | `progress() -> f32` | Normalized loop progress in `[0.0, 1.0)` over `dur()` frames (matches `u.progress`). |

## Semantics & greyscale conversion

- **Mid-frame execution**: `draw_shader(&shader)` processes everything drawn
  before it in the current frame. Anything drawn after it lands on top
  untouched, and multiple `draw_shader` calls chain in sequence.
- **Greyscale & dithering**: Hipparchia converts each shader's RGB output
  (clamped to `0..1`) to Rec. 601 luminance
  (`0.299 * r + 0.587 * g + 0.114 * b`) and quantizes it to the 128 gray levels
  (`round(luma * 127.0) / 127.0`), matching `image()` and `fill()`. Pixels
  drawn with `highlight()` are left unchanged at their exact spot color. If
  `dither(...)` is enabled, dithering runs after all drawing and shaders, so
  both the preview window and exported GIF show the final result.
- **Validation**: WGSL is validated immediately with `naga`. Errors report line
  and column numbers relative to your shader text without crashing the sketch
  or editor. Defining a function with the same name as a built-in helper
  reports the collision by name.
- **CPU fallback**: In browsers without WebGPU, pixel shaders cannot run on
  the CPU software rasterizer; the canvas is left unchanged and a single notice
  is logged once (not per frame).

## Built-in uniforms (`u`)

Every `PixelShader` receives a uniform struct `u` with these always-present
fields, followed by any custom uniforms you declare with `.uniform(...)`:

| Field | WGSL Type | Description |
|---|---|---|
| `u.resolution` | `vec2f` | Canvas width and height in pixels. |
| `u.mouse` | `vec2f` | Mouse cursor `(x, y)` in canvas pixels (`0..width`, `0..height`). |
| `u.time` | `f32` | Elapsed time in seconds (deterministic `(frame - 1) / fps` during GIF/headless export). |
| `u.frame` | `f32` | Current 1-based frame counter (`1.0`, `2.0`, ...). |
| `u.mouse_pressed` | `f32` | `1.0` while a mouse button is held down, `0.0` otherwise. |
| `u.progress` | `f32` | Normalized loop progress in `[0.0, 1.0)` over the frames set with `dur()`, or `0.0` when no duration is set. |

## Built-in WGSL helper library

All helpers below are automatically available inside `PixelShader`,
[`RenderShader`](../render_shader/), and [`ComputeShader`](../compute_shader/)
with no import or opt-in call (except `canvas(uv)`, which is `PixelShader`-only).
Unused functions are stripped by the WGSL compiler. See also
[Shaders overview](../shaders/) and [WGSL contract](../wgsl_contract/).

### Canvas sampling

| Signature | Description |
|---|---|
| `canvas(uv: vec2f) -> vec4f` | Sample the current canvas framebuffer at normalized coordinates `uv` (`(0, 0)` top-left to `(1, 1)` bottom-right); safe inside non-uniform control flow. |

### Texture sampling

Available in `PixelShader`, `RenderShader`, and `ComputeShader` for any [`Texture`](../texture/) bound with `.uniform(name, &tex)` (or `.texture` / `.texture_read` on `ComputeShader`).

| Signature | Description |
|---|---|
| `tex_sample(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f` | Sample a bound `Texture` at normalized UV `(0..1, 0..1)` using its configured nearest/linear and clamp/repeat settings; safe in all stages and branches. |
| `tex_load(t: texture_2d<f32>, coord: vec2u) -> vec4f` | Load one texel from a bound `Texture` at integer pixel coordinates (clamped to texture bounds). |
| `tex_gray(texel: vec4f) -> f32` | Extract the 128-level greyscale value in `[0.0, 1.0]` from a sampled or loaded texel. |
| `tex_is_highlight(texel: vec4f) -> bool` | Return `true` when a sampled or loaded texel belongs to the highlight layer. |
| `tex_alpha(texel: vec4f) -> f32` | Extract the alpha value in `[0.0, 1.0]` from a sampled or loaded texel. |
| `tex_size(t: texture_2d<f32>) -> vec2f` | Return the bound texture's `(width, height)` in pixels. |
| `tex_pixel(gray: f32, highlighted: bool) -> vec4f` | Pack a 128-level quantized grey value and highlight flag into Hipparchia's texture pixel format. |

### Per-cell hash (random in `[0, 1]`)

| Signature | Description |
|---|---|
| `hash11(p: f32) -> f32` | Deterministic 1D-to-1D hash in `[0, 1]`. |
| `hash21(p: vec2f) -> f32` | Deterministic 2D-to-1D hash in `[0, 1]`. |
| `hash31(p: vec3f) -> f32` | Deterministic 3D-to-1D hash in `[0, 1]`. |
| `hash12(p: f32) -> vec2f` | Deterministic 1D-to-2D hash with components in `[0, 1]`. |
| `hash22(p: vec2f) -> vec2f` | Deterministic 2D-to-2D hash with components in `[0, 1]`. |
| `hash32(p: vec3f) -> vec2f` | Deterministic 3D-to-2D hash with components in `[0, 1]`. |
| `hash13(p: f32) -> vec3f` | Deterministic 1D-to-3D hash with components in `[0, 1]`. |
| `hash23(p: vec2f) -> vec3f` | Deterministic 2D-to-3D hash with components in `[0, 1]`. |
| `hash33(p: vec3f) -> vec3f` | Deterministic 3D-to-3D hash with components in `[0, 1]`. |

### Noise

| Signature | Description |
|---|---|
| `simplex2d(p: vec2f) -> f32` | 2D Simplex gradient noise in `[-1, 1]`. |
| `simplex3d(p: vec3f) -> f32` | 3D Simplex gradient noise in `[-1, 1]`. |
| `simplex4d(p: vec4f) -> f32` | 4D Simplex gradient noise in `[-1, 1]`. |
| `perlin2d(p: vec2f) -> f32` | Classic 2D Perlin gradient noise in `[-1, 1]`. |
| `perlin3d(p: vec3f) -> f32` | Classic 3D Perlin gradient noise in `[-1, 1]`. |
| `value_noise2d(p: vec2f) -> f32` | Smooth 2D value noise in `[0, 1]`. |
| `value_noise3d(p: vec3f) -> f32` | Smooth 3D value noise in `[0, 1]`. |
| `worley2d(p: vec2f) -> vec2f` | 2D Worley/cellular noise returning `vec2f(F1, F2)` (distances to nearest and second-nearest feature points). |
| `worley3d(p: vec3f) -> vec2f` | 3D Worley/cellular noise returning `vec2f(F1, F2)` (distances to nearest and second-nearest feature points). |

### Fractal sums, domain warp & seamless loops

| Signature | Description |
|---|---|
| `fbm2d(p: vec2f, octaves: i32, lacunarity: f32, gain: f32) -> f32` | 2D fractal Brownian motion over `simplex2d`, normalized to `[-1, 1]` (`octaves` clamped to `1..=16`). |
| `fbm3d(p: vec3f, octaves: i32, lacunarity: f32, gain: f32) -> f32` | 3D fractal Brownian motion over `simplex3d`, normalized to `[-1, 1]`. |
| `ridged2d(p: vec2f, octaves: i32, lacunarity: f32, gain: f32) -> f32` | 2D ridged multifractal noise (`(1 - abs(n))^2` per octave), normalized to `[0, 1]`. |
| `turbulence2d(p: vec2f, octaves: i32, lacunarity: f32, gain: f32) -> f32` | 2D turbulence (`abs(simplex2d)` per octave), normalized to `[0, 1]`. |
| `domain_warp2d(p: vec2f, strength: f32, octaves: i32, lacunarity: f32, gain: f32) -> f32` | 2D domain-warped fBm in `[-1, 1]`, offsetting `p` by two fBm channels scaled by `strength`. |
| `simplex_loop2d(p: vec2f, progress: f32, radius: f32) -> f32` | Seamless looping 2D noise in `[-1, 1]` walking `simplex4d` around a circle of `radius`; repeats exactly from `progress = 0.0` to `1.0` (pass `u.progress`). |
| `fbm_loop2d(p: vec2f, progress: f32, radius: f32, octaves: i32, lacunarity: f32, gain: f32) -> f32` | Multi-octave seamless looping fBm built on `simplex_loop2d`; repeats exactly over `u.progress` for looping GIFs. |

### 2D Signed Distance Functions (shapes)

| Signature | Description |
|---|---|
| `sdf_circle(p: vec2f, radius: f32) -> f32` | Signed distance to a circle centered at the origin (negative inside, positive outside). |
| `sdf_box(p: vec2f, half_size: vec2f) -> f32` | Signed distance to an axis-aligned box with half-extents `half_size`. |
| `sdf_rounded_box(p: vec2f, half_size: vec2f, radius: f32) -> f32` | Signed distance to a box with corner rounding `radius`. |
| `sdf_segment(p: vec2f, a: vec2f, b: vec2f) -> f32` | Distance to the line segment between `a` and `b`. |
| `sdf_ring(p: vec2f, radius: f32, thickness: f32) -> f32` | Signed distance to a ring of center `radius` and band `thickness`. |

### SDF booleans, shaping & edge rendering

Use `sdf_smooth_union` (polynomial smooth minimum) by default: it has a local
blend zone of width `k` and leaves distances exact everywhere outside that zone.
Use `sdf_smooth_union_exp` (exponential smooth minimum) when chaining three or
more shapes and you want order-independent (associative) blending across all of
them. All smooth operations fall back to the exact hard boolean when `k <= 0.0`.

| Signature | Description |
|---|---|
| `sdf_union(d1: f32, d2: f32) -> f32` | Hard union (`min(d1, d2)`). |
| `sdf_intersect(d1: f32, d2: f32) -> f32` | Hard intersection (`max(d1, d2)`). |
| `sdf_subtract(d1: f32, d2: f32) -> f32` | Hard subtraction: carves `d1` out of `d2` (`max(-d1, d2)`). |
| `sdf_xor(d1: f32, d2: f32) -> f32` | Hard symmetric difference (regions inside exactly one shape). |
| `sdf_smooth_union(d1: f32, d2: f32, k: f32) -> f32` | Polynomial smooth union (`smin`) with blend radius `k` (default smooth union). |
| `sdf_smooth_union_exp(d1: f32, d2: f32, k: f32) -> f32` | Exponential smooth union (`smin`) with blend radius `k` (associative for 3+ shapes). |
| `sdf_smooth_intersect(d1: f32, d2: f32, k: f32) -> f32` | Polynomial smooth intersection (`smax`) with blend radius `k`. |
| `sdf_smooth_subtract(d1: f32, d2: f32, k: f32) -> f32` | Polynomial smooth subtraction carving `d1` out of `d2` with blend radius `k`. |
| `sdf_round(d: f32, radius: f32) -> f32` | Inflate and round a shape outward by `radius` (`d - radius`). |
| `sdf_onion(d: f32, thickness: f32) -> f32` | Turn a shape into a hollow shell (annular contour) of half-thickness `thickness` (`abs(d) - thickness`). |
| `sdf_fill(d: f32, feather: f32) -> f32` | Convert a signed distance into a `0..1` mask (`1.0` inside, `0.0` outside): crisp when `feather <= 0.0`, soft antialiased edge when `feather > 0.0`. |

### SDF 2D space operations

| Signature | Description |
|---|---|
| `sdf_translate(p: vec2f, offset: vec2f) -> vec2f` | Translate a shape by `+offset` (`p - offset`). |
| `sdf_rotate(p: vec2f, angle: f32) -> vec2f` | Rotate a shape counter-clockwise by `angle` radians. |
| `sdf_scale_point(p: vec2f, s: f32) -> vec2f` | Prepare sample point `p` for scaling a shape by `s`; pair with `sdf_scale_dist(d, s)`. |
| `sdf_scale_dist(d: f32, s: f32) -> f32` | Restore exact Euclidean distance after evaluating a shape at `sdf_scale_point(p, s)`. |
| `sdf_mirror_x(p: vec2f) -> vec2f` | Mirror space symmetrically across the Y axis (`vec2f(abs(p.x), p.y)`). |
| `sdf_mirror_y(p: vec2f) -> vec2f` | Mirror space symmetrically across the X axis (`vec2f(p.x, abs(p.y))`). |
| `sdf_mirror(p: vec2f) -> vec2f` | Four-way mirror symmetry across both axes (`abs(p)`). |
| `sdf_repeat(p: vec2f, spacing: vec2f) -> vec2f` | Infinite 2D domain repetition with cell size `spacing` (set a component to `0.0` to skip repeating that axis). |
| `sdf_repeat_limited(p: vec2f, spacing: vec2f, limit: vec2f) -> vec2f` | Finite domain repetition clamped to cell indices `-limit..=limit` per axis (`0.0` disables an axis). |

### Math, coordinates, greyscale & easing

| Signature | Description |
|---|---|
| `remap(value: f32, from_min: f32, from_max: f32, to_min: f32, to_max: f32) -> f32` | Linearly remap `value` from `[from_min, from_max]` into `[to_min, to_max]`. |
| `rotate2d(p: vec2f, angle: f32) -> vec2f` | Rotate 2D vector `p` by `angle` radians. |
| `to_polar(p: vec2f) -> vec2f` | Convert Cartesian `(x, y)` to `vec2f(radius, angle_radians)`. |
| `from_polar(polar: vec2f) -> vec2f` | Convert `vec2f(radius, angle_radians)` back to Cartesian `(x, y)`. |
| `pingpong(t: f32, length: f32) -> f32` | Bounce `t` smoothly back and forth between `0.0` and `length`. |
| `luminance(color: vec3f) -> f32` | Compute Rec. 601 greyscale luminance (`dot(color, vec3f(0.299, 0.587, 0.114))`). |
| `ease_in_quad(t: f32) -> f32` | Quadratic ease-in (`t` clamped to `[0, 1]`). |
| `ease_out_quad(t: f32) -> f32` | Quadratic ease-out (`t` clamped to `[0, 1]`). |
| `ease_in_out_quad(t: f32) -> f32` | Quadratic ease-in-out (`t` clamped to `[0, 1]`). |
| `ease_in_cubic(t: f32) -> f32` | Cubic ease-in (`t` clamped to `[0, 1]`). |
| `ease_out_cubic(t: f32) -> f32` | Cubic ease-out (`t` clamped to `[0, 1]`). |
| `ease_in_out_cubic(t: f32) -> f32` | Cubic ease-in-out (`t` clamped to `[0, 1]`). |
| `ease_in_sine(t: f32) -> f32` | Sine ease-in (`t` clamped to `[0, 1]`). |
| `ease_out_sine(t: f32) -> f32` | Sine ease-out (`t` clamped to `[0, 1]`). |
| `ease_in_out_sine(t: f32) -> f32` | Sine ease-in-out (`t` clamped to `[0, 1]`). |
| `ease_in_expo(t: f32) -> f32` | Exponential ease-in (`t` clamped to `[0, 1]`). |
| `ease_out_expo(t: f32) -> f32` | Exponential ease-out (`t` clamped to `[0, 1]`). |
| `ease_in_out_expo(t: f32) -> f32` | Exponential ease-in-out (`t` clamped to `[0, 1]`). |
