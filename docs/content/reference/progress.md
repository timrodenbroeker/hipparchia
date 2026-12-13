---
category: "Setup & lifecycle"
example_gif: "/gifs/ref/progress.gif"
title: "progress"
description: "Return normalized loop progress in `[0.0, 1.0)` over the duration set with `dur()` (matching `u.progress` in shaders)."
returns: "f32"
---

Returns the current loop phase in `[0.0, 1.0)` based on [`dur(frames)`](../dur/). Returns `0.0`
when no duration has been set. Matches `u.progress` inside WGSL shaders and makes seamless
looping GIFs straightforward.

```rust
let angle = progress() * 360.0;
```
