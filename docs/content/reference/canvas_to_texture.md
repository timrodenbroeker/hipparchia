---
category: "GPU"
example_gif: "/gifs/ref/canvas_to_texture.gif"
title: "canvas_to_texture"
description: "Copy the current canvas (grey + highlight layer) in draw order into one reusable internal Texture."
---

Snapshots the canvas at the moment of the call — in exact call order with shapes
and shaders — and returns a [`Texture`](../texture/) handle backed by **one
reusable internal texture** that is refreshed on every call (no per-frame
allocation).

The snapshot captures both the 128-level greyscale image and the highlight
layer, so shaders reading the texture via `tex_sample` / `tex_load` can inspect
both `tex_gray(px)` and `tex_is_highlight(px)`.

```rust
use hipparchia::prelude::*;

// Inside draw(): capture everything drawn so far into the reusable snapshot
let snap = canvas_to_texture();
self.post.set("prev", &snap);
```

Use [`canvas_to_texture_new`](../canvas_to_texture_new/) instead if you need
multiple independent snapshots alive at the same time (up to 16 textures per
sketch).
