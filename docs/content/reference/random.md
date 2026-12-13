---
category: "Random"
example_gif: "/gifs/ref/random.gif"
title: "random"
description: "Random value in [0, high) — Processing's one-argument random(high) (same as random_max)."
returns: "f32"
arguments:
  - name: high
    typ: f32
    desc: "exclusive upper bound"
---

```rust
let x = random(width() as f32);
let y = random(128.0);
```

See also [`random_unit`](/reference/random_unit/), [`random_max`](/reference/random_max/), and [`random_range`](/reference/random_range/).
