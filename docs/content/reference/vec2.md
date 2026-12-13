---
category: "Math"
title: "Vec2"
aliases:
  - "/reference/float2/"
description: "2-component `f32` vector (`vec2f` in WGSL, also available as Float2) for GPU buffers and shader uniforms."
---

`Vec2` is also available as `Float2` — use `Vec2` and `Float2` interchangeably.
It holds `(x, y)` with `Vec2::new(x, y)`, `Default` (zeros), `From` for `f32` /
`[f32; 2]` / `(f32, f32)`, component-wise `+ - * /` with vectors and scalars,
`length()`, `normalize()`, and `dot()`. Occupies 8 bytes per element in a
[`Buffer`](../buffer/) (`array<vec2f>`) and is accepted by `.uniform()` /
`.set()`.
