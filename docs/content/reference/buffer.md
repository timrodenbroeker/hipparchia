---
category: "GPU"
example_gif: "/gifs/ref/buffer.gif"
title: "Buffer"
description: "Host-owned GPU storage buffer shared between ComputeShader and RenderShader with zero CPU readback."
---

A `Buffer` stores an array of high-level value types (`Float`, `Float2`,
`Float3`, `Float4`, `Matrix2`, `Matrix3`, `Matrix4` or their aliases) on the
GPU. Layout follows WGSL storage-buffer rules automatically (`Float3` occupies
16 bytes, `Matrix3` columns are 16-byte aligned for 48 bytes total, and
`Matrix4` occupies 64 bytes).

```rust
use hipparchia::prelude::*;

let particles = Buffer::new::<Float4>(1000);
let points = Buffer::from_slice(&[
    Float2::new(32.0, 64.0),
    Float2::new(96.0, 64.0),
]);
points.write(&[Float2::new(64.0, 32.0)]);
```

## Rust API

| Function / Method | Signature | Description |
|---|---|---|
| `Buffer::new::<T>` | `Buffer::new::<T: BufferElement>(count: u32) -> Buffer` | Allocate a zero-initialized GPU buffer of `count` elements. |
| `Buffer::from_slice` | `Buffer::from_slice::<T: BufferElement>(data: &[T]) -> Buffer` | Allocate a GPU buffer initialized with `data`. |
| `Buffer::default` | `Buffer::default() -> Buffer` | Empty placeholder (`len() == 0`) for `#[derive(Default)]` structs. |
| `.write` | `.write::<T: BufferElement>(&self, data: &[T])` | Upload `data` starting at element `0` in exact call order with `dispatch` and `draw_*`. |
| `.len` | `.len(&self) -> u32` | Number of elements in the buffer (`0` when empty). |
| `.is_empty` | `.is_empty(&self) -> bool` | Whether the buffer contains zero elements. |

## Lifetime & limits

- Buffers are owned lazily by the sketch context, freed automatically on
  restart/loop/recompile, and isolated during GIF export.
- Caps: 4 MiB per buffer, 16 MiB total per sketch, 32 buffers per sketch.
  Zero-length or over-limit allocations log once and return an empty buffer;
  wrong-type or too-long writes log once and are skipped.
