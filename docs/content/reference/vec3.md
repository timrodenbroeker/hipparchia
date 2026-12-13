---
category: "Math"
title: "Vec3"
aliases:
  - "/reference/float3/"
description: "3-component `f32` vector (`vec3f` in WGSL, also available as Float3) for GPU buffers and shader uniforms."
---

`Vec3` is also available as `Float3` — use `Vec3` and `Float3` interchangeably.
It holds `(x, y, z)` with `Vec3::new(x, y, z)`, `Default` (zeros), `From` for
`f32` / `[f32; 3]` / `(f32, f32, f32)`, component-wise `+ - * /` with vectors
and scalars, `length()`, `normalize()`, `dot()`, and `cross()`. Following WGSL
storage-buffer rules, each `Vec3` occupies 16 bytes in a
[`Buffer`](../buffer/) (`array<vec3f>`).
