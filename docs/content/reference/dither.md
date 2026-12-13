---
category: "Post-processing"
example_gif: "/gifs/ref/dither.gif"
title: "dither"
description: "Enable dithering as a post-process: the rendered canvas is quantized to the given number of gray levels before it is shown in the window and recorded into the GIF. Call once in setup."
arguments:
  - name: algorithm
    typ: DitherAlgorithm
    desc: "Floyd (Floyd-Steinberg error diffusion), Bayer (4x4 ordered matrix), or BlueNoise (128x128 tileable blue-noise ordered map)"
  - name: colors
    typ: u8
    desc: "number of gray levels, clamped to 2..=16"
---

```rust
dither(DitherAlgorithm::Floyd, 3);     // 3 gray levels: black, mid gray, white
dither(DitherAlgorithm::Bayer, 4);     // 4 gray levels, regular ordered pattern
dither(DitherAlgorithm::BlueNoise, 3); // 3 gray levels, smooth flicker-free animation
```

Dithering runs on the GPU as a post-process on the offscreen canvas each frame
(4x4 Bayer and 128x128 BlueNoise as parallel fragment passes, Floyd-Steinberg as a
compute pass), after all drawing and shaders and before both the window blit and
GIF encoding — the preview and export always match. Because Hipparchia canvases
are at most 128×128 pixels, the 128×128 blue-noise map never repeats within a
frame. When WebGPU is unavailable (for example in the browser CPU fallback), a
byte-identical CPU implementation runs instead. Without `dither`, all 128 gray
levels are available.

**When to use which:** use `Floyd` for stills and one-off images (error
diffusion ripples across later pixels in raster order, which can make static
backgrounds flicker when something moves). Use `Bayer` or `BlueNoise` for
animation — both are per-pixel ordered dither passes, so static regions stay
rock-solid while other parts move, and `BlueNoise` looks smoother and more
organic than `Bayer`'s regular crosshatch pattern. When scrolling or panning
the whole canvas, pair `Bayer` or `BlueNoise` with `dither_offset(x, y)` so the
threshold pattern travels with the picture instead of staying fixed to screen
coordinates.

Pixels drawn with `highlight()` are excluded from dithering via an explicit
highlight mask and keep their exact spot color in both the preview and the
exported GIF. For Floyd-Steinberg, quantization error never crosses into
highlight pixels; error that would flow into a highlight neighbor is
redistributed to the remaining gray neighbors.

To mix different ordered dither algorithms or gray counts on specific shapes in
one sketch (or leave selected shapes at full 128 gray levels), use
`dither_for(algorithm, colors)`, `no_dither_for()`, and `dither_for_reset()`.
Untagged pixels continue to follow the global `dither()` setting unchanged.
