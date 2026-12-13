---
category: "Post-processing"
title: "UniformValue"
description: "Value type accepted by `.uniform(name, value)` and `.set(name, value)` on PixelShader, RenderShader, and ComputeShader."
---

Any type implementing `Into<UniformValue>` can be passed directly to `.uniform(name, value)`
and `.set(name, value)` on [`PixelShader`](../pixel_shader/),
[`RenderShader`](../render_shader/), and [`ComputeShader`](../compute_shader/).

## Supported Rust-to-WGSL mappings

| Rust type | WGSL declaration | Access in WGSL |
|---|---|---|
| `f32`, [`Float`](../float/) | `f32` | `u.<name>` |
| `[f32; 2]`, [`Float2`](../float2/) (`Vec2`) | `vec2f` | `u.<name>` |
| `[f32; 3]`, [`Float3`](../float3/) (`Vec3`) | `vec3f` | `u.<name>` |
| `[f32; 4]`, [`Float4`](../float4/) (`Vec4`) | `vec4f` | `u.<name>` |
| [`Matrix2`](../matrix2/) (`Float2x2`) | `mat2x2f` | `u.<name>` |
| [`Matrix3`](../matrix3/) (`Float3x3`) | `mat3x3f` | `u.<name>` |
| [`Matrix4`](../matrix4/) (`Float4x4`) | `mat4x4f` | `u.<name>` |
| `&Texture` ([`Texture`](../texture/)) | `texture_2d<f32>` + `sampler` | `<name>`, `<name>_sampler` (top-level scope, not `u.<name>`) |

```rust
self.shader = RenderShader::new(r#"..."#)
    .uniform("speed", 1.5_f32)
    .uniform("offset", Float2::new(0.2, -0.1))
    .uniform("model", Matrix4::identity())
    .uniform("albedo", &self.tex);
```

See [WGSL contract](../wgsl_contract/) for uniform alignment, limits, and texture binding rules.
