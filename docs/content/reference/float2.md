---
category: "Math"
title: "Float2"
description: "2-component `f32` vector (`vec2f` in WGSL, aliased as Vec2) for GPU buffers and shader uniforms."
---

`Float2` (also exported as [`Vec2`](../vec2/)) holds `(x, y)` with
`Float2::new(x, y)`, `Default` (zeros), `From` for `f32` / `[f32; 2]` /
`(f32, f32)`, component-wise `+ - * /` with vectors and scalars, `length()`,
`normalize()`, and `dot()`. Occupies 8 bytes per element in a
[`Buffer`](../buffer/) (`array<vec2f>`) and is accepted by `.uniform()` /
`.set()`.
