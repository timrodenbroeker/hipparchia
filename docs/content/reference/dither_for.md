---
category: "Post-processing"
example_gif: "/gifs/ref/dither_for.gif"
title: "dither_for"
description: "Set the per-draw ordered dither (Bayer or BlueNoise) and gray level count for shapes and draws emitted after this call, so one sketch can mix dither textures and color counts."
arguments:
  - name: algorithm
    typ: DitherAlgorithm
    desc: "Bayer (4x4 ordered matrix) or BlueNoise (128x128 tileable blue-noise map); Floyd is global-only and ignored with a one-time diagnostic"
  - name: colors
    typ: u8
    desc: "number of gray levels, clamped to 2..=16"
---

```rust
// Left half: 4x4 Bayer with 3 gray levels
dither_for(DitherAlgorithm::Bayer, 3);
rect(0.0, 0.0, 64.0, 128.0);

// Right half: 128x128 BlueNoise with 4 gray levels
dither_for(DitherAlgorithm::BlueNoise, 4);
rect(64.0, 0.0, 64.0, 128.0);

// Smooth undithered shape (full 128 gray levels, even with global dither())
no_dither_for();
circle(64.0, 64.0, 32.0);

// Return to untagged draws (inherit global dither(), if any)
dither_for_reset();
```

Each pixel painted by a draw stores its active dither choice (algorithm + color
count, or explicitly off via `no_dither_for()`) in a per-pixel tag buffer read
by the final dither pass. Ordered algorithms (`Bayer` and `BlueNoise`) mix
freely with zero seams or leakage between adjacent regions because every pixel
depends only on its own gray value, `(x, y)` coordinate (shifted by
`dither_offset`), and tag.

**Scoping:** mirrors `fill()`, `highlight()`, and `stroke()` — the active
`dither_for` choice persists across frames until changed and is unaffected by
`push()`/`pop()`. `background()` clears the canvas tag buffer back to untagged
for the cleared pixels. Call `no_dither_for()` to tag subsequent draws as
explicitly undithered (full 128 grays) or `dither_for_reset()` to return to
untagged draws that inherit the global `dither()` setting.

**Floyd is global-only:** `DitherAlgorithm::Floyd` uses raster-order error
diffusion across the frame, so `dither_for(DitherAlgorithm::Floyd, ...)` is
rejected (logs a one-time diagnostic and leaves the current `dither_for` state
unchanged). You can still combine global `dither(DitherAlgorithm::Floyd, n)`
with tagged `Bayer`, `BlueNoise`, or `no_dither_for()` regions: Floyd error
diffusion treats tagged pixels like the `highlight()` mask (no error crosses
into or out of a tagged pixel, and boundary error is redistributed among
remaining untagged gray neighbors), then each tagged ordered region is dithered
with its own algorithm and color count.

**Draw paths:**

- **Shapes** (`rect`, `square`, `circle`, `ellipse`, `line` / strokes),
  **images** (`image`, `image_size`), **`RenderShader`** draws (`draw_points`,
  `draw_lines`, `draw_triangles`, `draw_quads`, and `*_instanced`), and
  **`texture_to_canvas`** write the active dither tag on every visible pixel
  (fully transparent pixels in images, `RenderShader`s, and textures leave the
  underlying tag untouched).
- **`PixelShader`** (`draw_shader`): when `dither_for()` or `no_dither_for()` is
  active, `draw_shader` stamps that tag across the canvas; when untagged
  (default or after `dither_for_reset()`), `draw_shader` preserves existing
  per-pixel tags so fullscreen post-effects keep the dither choices of shapes
  drawn before them.
- **`canvas_to_texture`** snapshots 128-level gray values and the highlight
  layer only (not per-pixel dither tags).
- **`highlight()`** pixels always keep their exact spot color untouched by
  dithering regardless of the active `dither_for` tag.

**GIF export:** mixed per-draw dithering is baked into every rendered frame
before window display and GIF readback, so exported GIFs preserve every region
verbatim. Re-dithering later in the editor's GIF **Optimize** tab applies a
single whole-frame algorithm to the already-recorded frames (just like after
`dither_offset()`).
