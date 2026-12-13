---
category: "GPU"
example_gif: "/gifs/ref/draw_quads_instanced.gif"
title: "draw_quads_instanced"
description: "Instanced sized-quad draw: expands each `(index, instance)` vertex into a square of `size` canvas pixels."
arguments:
  - name: shader
    typ: "&RenderShader"
    desc: "the RenderShader created with RenderShader::new(...)"
  - name: vertex_count
    typ: "u32"
    desc: "vertices per instance (`index` in `0..vertex_count`)"
  - name: instances
    typ: "u32"
    desc: "number of instances (`instance` in `0..instances`)"
  - name: quad_size
    typ: "f32"
    desc: "side length of each square in canvas pixels"
---

```rust
draw_quads_instanced(&self.particles, 1, 1000, 3.0);
```

Expands each `(index, instance)` vertex into a centered `size × size` square,
copying its `Varyings` to all four corners. See
[RenderShader](../render_shader/).
