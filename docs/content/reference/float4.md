---
category: "Math"
title: "Float4"
description: "4-component `f32` vector (`vec4f` in WGSL, aliased as Vec4) for GPU buffers and shader uniforms."
---

`Float4` (also exported as [`Vec4`](../vec4/)) holds `(x, y, z, w)` with
`Float4::new(x, y, z, w)`, `Default` (zeros), `From` for `f32` / `[f32; 4]` /
`(f32, f32, f32, f32)`, component-wise `+ - * /` with vectors and scalars,
`length()`, `normalize()`, and `dot()`. Occupies 16 bytes per element in a
[`Buffer`](../buffer/) (`array<vec4f>`).
