---
category: "GPU"
example_gif: "/gifs/ref/draw_points_instanced.gif"
title: "draw_points_instanced"
description: "Draw instanced 1x1 pixel points using a compiled RenderShader (`PointList`)."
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
---

```rust
draw_points_instanced(&self.points, 1, 2048);
```

Invokes `vertex(index, instance)` for every `(index, instance)` pair. See
[RenderShader](../render_shader/) for the WGSL `vertex`/`fragment` contract and
built-in uniforms.
