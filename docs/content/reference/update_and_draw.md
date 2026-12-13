---
category: "Lists"
example_gif: "/gifs/ref/update_and_draw.gif"
title: "update_and_draw"
description: "Call update() on every Thing in a mixed list, then draw() on every Thing."
arguments:
  - name: things
    typ: "&mut List<Box<dyn Thing>>"
    desc: "mixed list of Thing objects"
---

```rust
fn draw(&mut self) {
    background(0);
    update_and_draw(&mut self.things);
}
```

See [`Thing`](/reference/thing/) for a complete example with `add_thing()`.
