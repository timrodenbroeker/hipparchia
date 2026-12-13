---
category: "GPU"
example_gif: "/gifs/ref/canvas_to_texture_new.gif"
title: "canvas_to_texture_new"
description: "Copy the current canvas (grey + highlight layer) in draw order into a freshly allocated Texture."
---

Snapshots the canvas at the moment of the call — in exact call order with shapes
and shaders — into a **brand-new [`Texture`](../texture/)** on each call.

The snapshot captures both the 128-level greyscale image and the highlight
layer. Each call counts toward the `16`-texture-per-sketch limit (exceeding it
logs once and returns an empty texture); for per-frame feedback loops, prefer
[`canvas_to_texture`](../canvas_to_texture/), which reuses a single internal
texture without allocating every frame.

```rust
use hipparchia::prelude::*;

background(10);
circle(64.0, 64.0, 40.0);
let saved = canvas_to_texture_new();
```
