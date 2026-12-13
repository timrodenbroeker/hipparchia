---
category: "Post-processing"
example_gif: "/gifs/ref/dither.gif"
title: "dither"
description: "Enable dithering as a post-process: the rendered canvas is quantized to the given number of gray levels before it is shown in the window and recorded into the GIF. Call once in setup."
arguments:
  - name: algorithm
    typ: DitherAlgorithm
    desc: "Floyd (Floyd-Steinberg error diffusion), Bayer (4x4 ordered matrix), or BlueNoise (64x64 tileable blue-noise ordered map)"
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
(4x4 Bayer and 64x64 BlueNoise as parallel fragment passes, Floyd-Steinberg as a
compute pass), after all drawing and shaders and before both the window blit and
GIF encoding — the preview and export always match. When WebGPU is unavailable
(for example in the browser CPU fallback), a byte-identical CPU implementation
runs instead. Without `dither`, all 128 gray levels are available.

**When to use which:** use `Floyd` for stills and one-off images (error
diffusion ripples across later pixels in raster order, which can make static
backgrounds flicker when something moves). Use `Bayer` or `BlueNoise` for
animation — both are per-pixel ordered dither passes, so static regions stay
rock-solid while other parts move, and `BlueNoise` looks smoother and more
organic than `Bayer`'s regular crosshatch pattern.

Pixels drawn with `highlight()` are excluded from dithering via an explicit
highlight mask and keep their exact spot color in both the preview and the
exported GIF. For Floyd-Steinberg, quantization error never crosses into
highlight pixels; error that would flow into a highlight neighbor is
redistributed to the remaining gray neighbors.
