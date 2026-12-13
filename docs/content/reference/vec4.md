---
category: "Math"
title: "Vec4"
aliases:
  - "/reference/float4/"
description: "4-component `f32` vector (`vec4f` in WGSL, also available as Float4) for GPU buffers and shader uniforms."
---

`Vec4` is also available as `Float4` — use `Vec4` and `Float4` interchangeably.
It holds `(x, y, z, w)` with `Vec4::new(x, y, z, w)`, `Default` (zeros), `From`
for `f32` / `[f32; 4]` / `(f32, f32, f32, f32)`, component-wise `+ - * /` with
vectors and scalars, `length()`, `normalize()`, and `dot()`. Occupies 16 bytes
per element in a [`Buffer`](../buffer/) (`array<vec4f>`).
