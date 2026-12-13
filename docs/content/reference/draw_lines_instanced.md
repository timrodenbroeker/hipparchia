---
category: "GPU"
example_gif: "/gifs/ref/draw_lines_instanced.gif"
title: "draw_lines_instanced"
description: "Draw instanced line segments (2 vertices per line) using a compiled RenderShader (`LineList`)."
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
draw_lines_instanced(&self.spokes, 2, 128);
```

Invokes `vertex(index, instance)` for every `(index, instance)` pair, pairing
consecutive vertices within each instance into line segments. See
[RenderShader](../render_shader/) for the WGSL `vertex`/`fragment` contract and
built-in uniforms.
