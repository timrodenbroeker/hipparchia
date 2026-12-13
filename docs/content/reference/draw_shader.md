---
category: "GPU"
example_gif: "/gifs/ref/draw_shader.gif"
title: "draw_shader"
description: "Apply a compiled PixelShader to everything drawn so far in the current frame. Shapes drawn afterwards land on top, and multiple calls chain in order."
arguments:
  - name: shader
    typ: "&PixelShader"
    desc: "the PixelShader created with PixelShader::new(...)"
---

```rust
self.shader.set("strength", 0.05);
draw_shader(&self.shader);
```

See [PixelShader](../pixel_shader/) for the full uniform block (`u`),
`canvas(uv)` sampling, greyscale conversion rules, and built-in WGSL helper
library.
