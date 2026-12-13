---
category: "Post-processing"
title: "ComputeShader"
description: "Compile a custom WGSL compute shader (`fn main(id: vec3u)`) for GPU-side simulations and buffer updates."
---

A `ComputeShader` runs custom WGSL compute passes on GPU [`Buffer`](../buffer/)s
without GPU-to-CPU readback. Write a plain `fn main(id: vec3u)` function —
Hipparchia supplies `@compute`, workgroup sizes (`64` for 1D, `8x8` for 2D,
`4x4x4` for 3D), and an automatic bounds check so `id` never exceeds the
dispatched invocation count.

```rust
use hipparchia::prelude::*;

let particles = Buffer::new::<Float4>(1000);
let step = ComputeShader::new(r#"
    fn main(id: vec3u) {
        let p = particles[id.x];
        particles[id.x] = vec4f((p.xy + p.zw + u.resolution) % u.resolution, p.zw);
    }
"#)
.buffer("particles", &particles);

dispatch(&step, 1000);
```

## Rust API

| Function / Method | Signature | Description |
|---|---|---|
| `ComputeShader::new` | `ComputeShader::new(source: impl Into<String>) -> ComputeShader` | Compile and validate WGSL source defining `fn main(id: vec3u)`. |
| `ComputeShader::default` | `ComputeShader::default() -> ComputeShader` | Empty placeholder for `#[derive(Default)]` sketch fields initialized in `setup`. |
| `.uniform` | `.uniform(name, value) -> Self` | Declare a custom uniform exposed as `u.<name>`. |
| `.set` | `.set(&mut self, name, value)` | Update a declared custom uniform's value. |
| `.buffer` | `.buffer(name, &buf) -> Self` | Bind a GPU `Buffer` read-write (`var<storage, read_write> <name>: array<T>`). |
| `.buffer_read` | `.buffer_read(name, &buf) -> Self` | Bind a GPU `Buffer` read-only (`var<storage, read> <name>: array<T>`). |
| `.set_buffer` | `.set_buffer(&mut self, name, &buf)` | Swap a bound buffer to another `Buffer` of the same element type (keeping its access mode). |
| `dispatch` | `dispatch(&cs, count)` | Run 1D invocations `0..count` (`id.y = 0`, `id.z = 0`). Allowed in `setup()` and `draw()`. |
| `dispatch_2d` | `dispatch_2d(&cs, width, height)` | Run 2D invocations `0..width` × `0..height`. |
| `dispatch_3d` | `dispatch_3d(&cs, x, y, z)` | Run 3D invocations `0..x` × `0..y` × `0..z`. |

## Uniforms, helpers & constraints

- Receives the same built-in `u` struct (`u.resolution`, `u.mouse`, `u.time`,
  `u.frame`, `u.mouse_pressed`, `u.progress`) and shared noise/hash/SDF/math
  helpers as [PixelShader](../pixel_shader/). `canvas(uv)` is not available.
- Up to 4 buffers per shader; the same buffer cannot be bound twice read-write
  (or both read and read-write) on one `ComputeShader`.
- Atomics, `workgroupBarrier`, and `var<workgroup>` shared memory are not
  supported and are rejected during validation.
- In browsers without WebGPU, `ComputeShader` dispatches are skipped with a
  single notice.
