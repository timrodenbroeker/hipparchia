---
category: "Math"
title: "Matrix4"
description: "4×4 column-major `f32` matrix (`mat4x4f` in WGSL, aliased as Float4x4) for GPU buffers and shader uniforms."
---

`Matrix4` (also exported as [`Float4x4`](../float4x4/)) stores four [`Float4`](../float4/)
columns with `Matrix4::new(c0, c1, c2, c3)`, `Matrix4::identity()`, `Default`
(zeros), `From` for `f32` / arrays / tuples, matrix `*` matrix, matrix `*`
`Float4`, and `transpose()`. Occupies 64 bytes in a [`Buffer`](../buffer/)
(`array<mat4x4f>`) and is accepted by `.uniform()` / `.set()`.
