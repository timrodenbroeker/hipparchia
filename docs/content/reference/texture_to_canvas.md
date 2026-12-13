---
category: "GPU"
example_gif: "/gifs/ref/texture_to_canvas.gif"
title: "texture_to_canvas"
description: "Copy a Texture onto the canvas in draw order, restoring both 128-level grey and highlight pixels."
arguments:
  - name: "texture"
    typ: "&Texture"
    desc: "Texture to copy onto the canvas (grey + highlight layer)."
---

Copies a [`Texture`](../texture/) onto the canvas at the current point in draw
order, restoring both its 128-level greyscale values and its highlight layer
(using the sketch's locked [`HighlightColor`](../highlight_color/), defaulting
to `HighlightColor::Red` if `highlight()` has not been called yet).

This is the intended output step after writing pixels in a
[`ComputeShader`](../compute_shader/) via `dispatch_2d`: compute shaders never
write directly into the canvas — always write into a `Texture` and copy it onto
the canvas with `texture_to_canvas(&tex)`.

```rust
use hipparchia::prelude::*;

dispatch_2d(&self.sim, self.tex.width(), self.tex.height());
texture_to_canvas(&self.tex);
```
