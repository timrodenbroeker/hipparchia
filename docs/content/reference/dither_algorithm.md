---
category: "Constants & types"
title: "DitherAlgorithm"
description: "Dithering algorithm used by dither(): error diffusion or ordered threshold map."
---

| Variant | Description |
|---|---|
| `DitherAlgorithm::Floyd` | Floyd-Steinberg error diffusion: each gray pixel's quantization error is distributed to its right, bottom-left, bottom and bottom-right neighbors (redistributed among remaining gray neighbors at `highlight()` borders). Smooth gradients, slight noise texture; best for stills and one-off images. |
| `DitherAlgorithm::Bayer` | Ordered dithering with a 4x4 Bayer matrix: each gray pixel is compared against a threshold from the matrix (`highlight()` pixels stay untouched). Regular, crosshatch-like pattern, no error accumulation; stable for animation. |
| `DitherAlgorithm::BlueNoise` | Ordered dithering with a 64x64 tileable blue-noise threshold map: each gray pixel depends only on its own value and map position (`highlight()` pixels stay untouched). Smoother and more organic than `Bayer`, with zero flicker on static regions during animation. |

**When to use which:** `Floyd` is best for stills and one-off images; `Bayer`
and `BlueNoise` are best for animation because static regions never flicker
when something else moves (`BlueNoise` looks smoother than `Bayer`).

```rust
use hipparchia::prelude::*;

dither(DitherAlgorithm::Floyd, 3);
dither(DitherAlgorithm::Bayer, 16);
dither(DitherAlgorithm::BlueNoise, 3);
```
