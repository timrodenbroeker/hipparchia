---
category: "Shaders"
title: "BufferElement"
description: "Sealed trait implemented for the seven GPU value types storable in a Buffer (Float, Float2, Float3, Float4, Matrix2, Matrix3, Matrix4)."
---

`BufferElement` marks types that can be stored in a GPU [`Buffer`](../buffer/)
via `Buffer::new::<T>`, `Buffer::from_slice`, and `Buffer::write`.

Implemented for: [`Float`](../float/), [`Vec2`](../vec2/) (`Float2`),
[`Vec3`](../vec3/) (`Float3`), [`Vec4`](../vec4/) (`Float4`),
[`Matrix2`](../matrix2/) (`Float2x2`), [`Matrix3`](../matrix3/) (`Float3x3`),
and [`Matrix4`](../matrix4/) (`Float4x4`).
