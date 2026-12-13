---
category: "Post-processing"
example_gif: "/gifs/ref/dither_offset.gif"
title: "dither_offset"
description: "Shift the ordered dither threshold map (Bayer or BlueNoise) by (x, y) pixels with wraparound, so the dither pattern can move with scrolling or panning content."
arguments:
  - name: x
    typ: i32
    desc: "horizontal pattern offset in pixels (wraps at the tile width)"
  - name: y
    typ: i32
    desc: "vertical pattern offset in pixels (wraps at the tile height)"
---

```rust
dither(DitherAlgorithm::BlueNoise, 3);
// Inside draw(): shift the ordered pattern along with horizontal scroll
dither_offset(scroll_x, 0);
```

By default, ordered dithering (`Bayer` and `BlueNoise`) anchors its threshold
map to screen coordinates `(0, 0)`. That keeps static regions rock-solid, but
when the whole canvas scrolls or pans, moving gradients appear to "swim"
through the stationary dot pattern.

Calling `dither_offset(x, y)` shifts the threshold-map lookup by `(x, y)`
pixels (sampling at `(px - x, py - y)` wrapped over the tile — 4×4 for `Bayer`,
128×128 for `BlueNoise`, including negative values). When your scene shifts by
`(dx, dy)` pixels and you pass `dither_offset(dx, dy)`, the dither dots travel
with the picture instead of staying fixed to the screen.

**When to use it:** use `dither_offset` for whole-canvas scrolling, panning, or
camera motion. Because there is a single whole-screen threshold map per frame,
it cannot pin the pattern to individual objects moving independently.

**Interaction with algorithms, highlights, and GIF export:**

- `DitherAlgorithm::Floyd` uses error diffusion rather than a threshold map, so
  it ignores `dither_offset`.
- Pixels drawn with `highlight()` remain untouched by dithering at any offset.
- When a sketch calls `dither()` and `dither_offset()`, the shifted dither
  pattern is baked into every rendered frame before preview and GIF export.
  Re-dithering frames later in the editor's GIF **Optimize** tab always uses a
  fixed `(0, 0)` offset and does not honour per-frame `dither_offset` values.
