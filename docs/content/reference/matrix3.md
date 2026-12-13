---
category: "Math"
title: "Matrix3"
description: "3×3 column-major `f32` matrix (`mat3x3f` in WGSL, aliased as Float3x3) for GPU buffers and shader uniforms."
---

`Matrix3` (also exported as [`Float3x3`](../float3x3/)) stores three [`Float3`](../float3/)
columns with `Matrix3::new(c0, c1, c2)`, `Matrix3::identity()`, `Default`
(zeros), `From` for `f32` / arrays / tuples, matrix `*` matrix, matrix `*`
`Float3`, and `transpose()`. Following WGSL layout rules, each column is
16-byte aligned (48 bytes total in a [`Buffer`](../buffer/) or uniform).
