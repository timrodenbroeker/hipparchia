---
category: "Setup & lifecycle"
example_gif: "/gifs/ref/time.gif"
title: "time"
description: "Return elapsed sketch time in seconds (matching `u.time` in shaders)."
returns: "f32"
---

Returns elapsed sketch time in seconds. During GIF export and headless rendering, `time()`
advances deterministically as `(frame_count() - 1) / fps` so animations match frame-for-frame.

```rust
let wave = sin(time() * 180.0);
```
