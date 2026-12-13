---
category: "Math"
title: "Matrix4"
aliases:
  - "/reference/float4x4/"
description: "4×4 column-major `f32` matrix (`mat4x4f` in WGSL, also available as Float4x4) for GPU buffers and shader uniforms."
---

`Matrix4` is also available as `Float4x4` — use `Matrix4` and `Float4x4`
interchangeably. It stores four [`Vec4`](../vec4/) columns with
`Matrix4::new(c0, c1, c2, c3)`, `Matrix4::identity()`, `Default` (zeros),
`From` for `f32` / arrays / tuples, matrix `*` matrix, matrix `*` `Vec4`, and
`transpose()`. Occupies 64 bytes in a [`Buffer`](../buffer/) (`array<mat4x4f>`)
and is accepted by `.uniform()` / `.set()`.
