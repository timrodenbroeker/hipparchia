---
category: "GPU"
example_gif: "/gifs/ref/draw_triangles_instanced.gif"
title: "draw_triangles_instanced"
description: "Draw instanced triangles (3 vertices per triangle) using a compiled RenderShader (`TriangleList`)."
arguments:
  - name: shader
    typ: "&RenderShader"
    desc: "the RenderShader created with RenderShader::new(...)"
  - name: vertex_count
    typ: "u32"
    desc: "vertices per instance (`index` in `0..vertex_count`, e.g. `6` for a quad)"
  - name: instances
    typ: "u32"
    desc: "number of instances (`instance` in `0..instances`)"
---

```rust
draw_triangles_instanced(&self.discs, 6, 512);
```

Commonly used with `vertex_count = 6` to draw instanced quads (for example,
antialiased SDF discs or sprites). See [RenderShader](../render_shader/) for
the WGSL `vertex`/`fragment` contract and built-in uniforms.
