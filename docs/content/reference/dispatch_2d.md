---
category: "GPU"
example_gif: "/gifs/ref/dispatch_2d.gif"
title: "dispatch_2d"
description: "Run a ComputeShader for 2D invocations `id.x` in `0..width` and `id.y` in `0..height` (`id.z = 0`)."
arguments:
  - name: shader
    typ: "&ComputeShader"
    desc: "the ComputeShader created with ComputeShader::new(...)"
  - name: w
    typ: "u32"
    desc: "invocations along X"
  - name: h
    typ: "u32"
    desc: "invocations along Y (`w * h` capped at 262,144)"
---

```rust
dispatch_2d(&self.grid, 64, 64);
```

Uses an `8x8` workgroup size with automatic bounds checking. Allowed in both
`setup()` and `draw()`. See [ComputeShader](../compute_shader/).
