---
category: "Post-processing"
title: "BufferElement"
description: "Sealed trait implemented for the seven GPU value types storable in a Buffer (Float, Float2, Float3, Float4, Matrix2, Matrix3, Matrix4)."
---

`BufferElement` marks types that can be stored in a GPU [`Buffer`](../buffer/)
via `Buffer::new::<T>`, `Buffer::from_slice`, and `Buffer::write`.

Implemented for: [`Float`](../float/), [`Float2`](../float2/) (`Vec2`),
[`Float3`](../float3/) (`Vec3`), [`Float4`](../float4/) (`Vec4`),
[`Matrix2`](../matrix2/) (`Float2x2`), [`Matrix3`](../matrix3/) (`Float3x3`),
and [`Matrix4`](../matrix4/) (`Float4x4`).
