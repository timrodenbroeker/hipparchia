---
category: "Post-processing"
title: "no_dither_for"
description: "Disable dithering for subsequent draws so their pixels keep full 128 gray levels even when global dither() is active."
---

```rust
dither(DitherAlgorithm::BlueNoise, 3);
// Background and untagged shapes use global BlueNoise(3)
rect(0.0, 0.0, 128.0, 128.0);

// This circle keeps smooth 128-level grays
no_dither_for();
circle(64.0, 64.0, 48.0);

// Return to inheriting global dither()
dither_for_reset();
```

Sets the per-draw dither tag to explicitly **off** (mirroring `no_fill()` and
`no_stroke()`). Pixels painted while `no_dither_for()` is active bypass both
global `dither()` and per-draw ordered dithering, keeping all 128 gray levels.
When global `dither(DitherAlgorithm::Floyd, ...)` is active, Floyd error
diffusion treats `no_dither_for()` pixels like the `highlight()` mask so no
error crosses into or out of them.

See [`dither_for`](/reference/dither_for/) for full scoping and draw-path
details.
