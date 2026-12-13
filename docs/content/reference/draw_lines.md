---
category: "GPU"
example_gif: "/gifs/ref/draw_lines.gif"
title: "draw_lines"
description: "Draw line segments (2 vertices per line) using a compiled RenderShader (`LineList`)."
arguments:
  - name: shader
    typ: "&RenderShader"
    desc: "the RenderShader created with RenderShader::new(...)"
  - name: vertex_count
    typ: "u32"
    desc: "total number of vertices (`2 * line_count`, `index` in `0..vertex_count`)"
---

```rust
draw_lines(&self.lines, 64 * 2);
```

Each consecutive pair of vertices (`(0, 1)`, `(2, 3)`, ...) forms one 1-pixel
line segment. See [RenderShader](../render_shader/) for the WGSL
`vertex`/`fragment` contract and built-in uniforms.
