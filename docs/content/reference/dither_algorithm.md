---
category: "Constants & types"
title: "DitherAlgorithm"
description: "Dithering algorithm used by dither() and dither_for(): error diffusion or ordered threshold map."
---

| Variant | Description |
|---|---|
| `DitherAlgorithm::Floyd` | Floyd-Steinberg error diffusion: each gray pixel's quantization error is distributed to its right, bottom-left, bottom and bottom-right neighbors (redistributed among remaining gray neighbors at `highlight()` and `dither_for()` borders). Smooth gradients, slight noise texture; best for stills and one-off images. Global-only (`dither()`); rejected by `dither_for()` and ignores `dither_offset()`. |
| `DitherAlgorithm::Bayer` | Ordered dithering with a 4x4 Bayer matrix: each gray pixel is compared against a threshold from the matrix (`highlight()` pixels stay untouched). Regular, crosshatch-like pattern, no error accumulation; stable for animation, works with both `dither()` and `dither_for()`, and can be shifted with `dither_offset()`. |
| `DitherAlgorithm::BlueNoise` | Ordered dithering with a 128x128 tileable blue-noise threshold map (never repeats on Hipparchia canvases up to 128×128): each gray pixel depends only on its own value and map position (`highlight()` pixels stay untouched). Smoother and more organic than `Bayer`, with zero flicker on static regions during animation; works with both `dither()` and `dither_for()`, and can be shifted with `dither_offset()` for scrolling or panning scenes. |

**When to use which:** `Floyd` is best for stills and one-off images (global
`dither()` only); `Bayer` and `BlueNoise` are best for animation because static
regions never flicker when something else moves (`BlueNoise` looks smoother than
`Bayer`), and can be mixed per shape with `dither_for(algorithm, colors)`. Pair
`Bayer` or `BlueNoise` with `dither_offset(x, y)` when scrolling or panning the
canvas so the dither dots travel with the picture.

```rust
use hipparchia::prelude::*;

dither(DitherAlgorithm::Floyd, 3);
dither(DitherAlgorithm::Bayer, 16);
dither(DitherAlgorithm::BlueNoise, 3);
dither_for(DitherAlgorithm::Bayer, 4);
```
