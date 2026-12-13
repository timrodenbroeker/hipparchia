---
category: "GPU"
example_gif: "/gifs/ref/dispatch_3d.gif"
title: "dispatch_3d"
description: "Run a ComputeShader for 3D invocations `id.x` in `0..x`, `id.y` in `0..y`, `id.z` in `0..z`."
arguments:
  - name: shader
    typ: "&ComputeShader"
    desc: "the ComputeShader created with ComputeShader::new(...)"
  - name: x
    typ: "u32"
    desc: "invocations along X"
  - name: y
    typ: "u32"
    desc: "invocations along Y"
  - name: z
    typ: "u32"
    desc: "invocations along Z (`x * y * z` capped at 262,144)"
---

```rust
dispatch_3d(&self.volume, 16, 16, 16);
```

Uses a `4x4x4` workgroup size with automatic bounds checking. Allowed in both
`setup()` and `draw()`. See [ComputeShader](../compute_shader/).
