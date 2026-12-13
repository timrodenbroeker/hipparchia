---
category: "Math"
title: "Float"
description: "32-bit floating-point scalar value type (`f32` in WGSL) for GPU buffers and shader uniforms."
---

`Float` wraps a single `f32` (`Float::new(x)` or `Float(x)`), with `Default`
(`0.0`), `From<f32>`, arithmetic (`+`, `-`, `*`, `/`) with `Float` and `f32`,
and direct support in [`Buffer`](../buffer/) (`array<f32>`) and shader
`.uniform()` / `.set()`.

```rust
let buf = Buffer::from_slice(&[Float::new(0.25), Float::from(0.75)]);
```
