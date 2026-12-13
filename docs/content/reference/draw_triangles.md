---
category: "GPU"
example_gif: "/gifs/ref/draw_triangles.gif"
title: "draw_triangles"
description: "Draw triangles (3 vertices per triangle) using a compiled RenderShader (`TriangleList`)."
arguments:
  - name: shader
    typ: "&RenderShader"
    desc: "the RenderShader created with RenderShader::new(...)"
  - name: vertex_count
    typ: "u32"
    desc: "total number of vertices (`3 * triangle_count`, `index` in `0..vertex_count`)"
---

```rust
draw_triangles(&self.mesh, 24 * 24 * 6);
```

Each consecutive group of 3 vertices forms one triangle, alpha-blended onto the
canvas in exact draw order. See [RenderShader](../render_shader/) for the WGSL
`vertex`/`fragment` contract and built-in uniforms.
