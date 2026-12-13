---
category: "Math"
title: "Float3"
description: "3-component `f32` vector (`vec3f` in WGSL, aliased as Vec3) for GPU buffers and shader uniforms."
---

`Float3` (also exported as [`Vec3`](../vec3/)) holds `(x, y, z)` with
`Float3::new(x, y, z)`, `Default` (zeros), `From` for `f32` / `[f32; 3]` /
`(f32, f32, f32)`, component-wise `+ - * /` with vectors and scalars,
`length()`, `normalize()`, `dot()`, and `cross()`. Following WGSL storage-buffer
rules, each `Float3` occupies 16 bytes in a [`Buffer`](../buffer/)
(`array<vec3f>`).
