---
category: "GPU"
example_gif: "/gifs/ref/draw_quads.gif"
title: "draw_quads"
description: "Expand each vertex of a RenderShader into a square of `size` canvas pixels centered on the vertex."
arguments:
  - name: shader
    typ: "&RenderShader"
    desc: "the RenderShader created with RenderShader::new(...)"
  - name: count
    typ: "u32"
    desc: "number of quad centers to draw (`index` in `0..count`, `instance = 0`)"
  - name: quad_size
    typ: "f32"
    desc: "side length of each square in canvas pixels"
---

```rust
draw_quads(&self.dots, 256, 4.0);
```

Expands every vertex returned by `vertex(index, 0)` into a `size × size` square
centered on `pos`, copying its `Varyings` to all four corners. Plain
[`draw_points`](../draw_points/) stays 1×1 pixel. See
[RenderShader](../render_shader/).
