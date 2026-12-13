---
category: "GPU"
example_gif: "/gifs/ref/draw_points.gif"
title: "draw_points"
description: "Draw 1x1 pixel points using a compiled RenderShader (`PointList`)."
arguments:
  - name: shader
    typ: "&RenderShader"
    desc: "the RenderShader created with RenderShader::new(...)"
  - name: count
    typ: "u32"
    desc: "number of point vertices to invoke (`index` in `0..count`, `instance = 0`)"
---

```rust
draw_points(&self.points, 512);
```

Draws native 1x1 pixel points; for larger dots or sprites, use
[`draw_triangles_instanced`](../draw_triangles_instanced/) with 6 vertices per
quad. See [RenderShader](../render_shader/) for the WGSL `vertex`/`fragment`
contract and built-in uniforms.
