---
category: "Math"
title: "Matrix2"
aliases:
  - "/reference/float2x2/"
description: "2×2 column-major `f32` matrix (`mat2x2f` in WGSL, also available as Float2x2) for GPU buffers and shader uniforms."
---

`Matrix2` is also available as `Float2x2` — use `Matrix2` and `Float2x2`
interchangeably. It stores two [`Vec2`](../vec2/) columns with
`Matrix2::new(c0, c1)`, `Matrix2::identity()`, `Default` (zeros), `From` for
`f32` / arrays / tuples, matrix `*` matrix, matrix `*` `Vec2`, and
`transpose()`. Occupies 16 bytes in a [`Buffer`](../buffer/) (`array<mat2x2f>`)
and is accepted by `.uniform()` / `.set()`.
