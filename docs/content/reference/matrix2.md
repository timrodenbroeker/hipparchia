---
category: "Math"
title: "Matrix2"
description: "2×2 column-major `f32` matrix (`mat2x2f` in WGSL, aliased as Float2x2) for GPU buffers and shader uniforms."
---

`Matrix2` (also exported as [`Float2x2`](../float2x2/)) stores two [`Float2`](../float2/)
columns with `Matrix2::new(c0, c1)`, `Matrix2::identity()`, `Default` (zeros),
`From` for `f32` / arrays / tuples, matrix `*` matrix, matrix `*` `Float2`, and
`transpose()`. Occupies 16 bytes in a [`Buffer`](../buffer/) (`array<mat2x2f>`)
and is accepted by `.uniform()` / `.set()`.
