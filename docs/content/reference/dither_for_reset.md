---
category: "Post-processing"
title: "dither_for_reset"
description: "Clear the per-draw dither choice back to untagged so subsequent draws inherit the global dither() setting (if any)."
---

```rust
dither(DitherAlgorithm::Floyd, 3);
dither_for(DitherAlgorithm::BlueNoise, 4);
circle(64.0, 64.0, 48.0); // BlueNoise(4)

dither_for_reset();
rect(8.0, 8.0, 32.0, 32.0); // untagged -> inherits global Floyd(3)
```

Resets the per-draw dither state set by `dither_for()` or `no_dither_for()` back
to **untagged**, so shapes and draws emitted afterwards follow the global
`dither()` setting (or remain at full 128 gray levels if no global `dither()`
is configured). Also useful before a fullscreen `draw_shader()` post-effect so
it preserves the per-pixel dither tags of shapes drawn before it.

See [`dither_for`](/reference/dither_for/) for full scoping and draw-path
details.
