---
category: "GPU"
example_gif: "/gifs/ref/dispatch.gif"
title: "dispatch"
description: "Run a ComputeShader for 1D invocations `id.x` in `0..count` (`id.y = 0`, `id.z = 0`)."
arguments:
  - name: shader
    typ: "&ComputeShader"
    desc: "the ComputeShader created with ComputeShader::new(...)"
  - name: count
    typ: "u32"
    desc: "number of 1D invocations (not workgroups; capped at 262,144)"
---

```rust
dispatch(&self.step, 1000);
```

Executes in exact call order with `Buffer::write`, other `dispatch*` calls, and
`draw_*` calls. Allowed in both `setup()` and `draw()`. See
[ComputeShader](../compute_shader/).
