---
category: "GPU"
example_gif: "/gifs/ref/clear_depth.gif"
title: "clear_depth"
description: "Clear the 3D depth buffer mid-frame for clip-space RenderShader draws."
---

Clears the depth buffer to `1.0` at the point of the call, in exact draw order
with surrounding draws. Only affects 3D clip-space
[`RenderShader`](../render_shader/) passes (`Vertex(vec4f, ...)`); 2D drawing
and canvas-pixel `RenderShader`s do not use the depth buffer.

Depth is cleared automatically at the start of each frame (and on mid-frame
`background()` calls), so you only need `clear_depth()` when layering separate
3D passes in the same frame — for example, drawing a 3D foreground object on top
of a 3D scene regardless of depth.

```rust
use hipparchia::prelude::*;

draw_triangles(&self.scene_3d, 36);
clear_depth();
draw_triangles(&self.overlay_3d, 12);
```
