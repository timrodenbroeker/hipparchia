//! High-level numeric value types shared across GPU [`Buffer`](crate::Buffer)s
//! and shader uniforms (`PixelShader`, `RenderShader`, `ComputeShader`):
//! [`Float`], [`Float2`], [`Float3`], [`Float4`], [`Matrix2`], [`Matrix3`], and
//! [`Matrix4`], plus ergonomic aliases [`Vec2`], [`Vec3`], [`Vec4`],
//! [`Float2x2`], [`Float3x3`], and [`Float4x4`].
//!
//! Layout inside GPU buffers follows WGSL storage-buffer rules automatically
//! (`Float3` occupies 16 bytes, `Matrix3` columns are 16-byte aligned for 48
//! bytes total, and `Matrix4` occupies 64 bytes).

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// 32-bit floating-point scalar value (`f32` in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Float(pub f32);

impl Float {
    /// Construct a [`Float`] from an `f32`.
    pub fn new(x: f32) -> Self {
        Self(x)
    }

    /// Return the underlying `f32` value.
    pub fn value(self) -> f32 {
        self.0
    }
}

impl From<f32> for Float {
    fn from(v: f32) -> Self {
        Self(v)
    }
}

impl From<Float> for f32 {
    fn from(v: Float) -> Self {
        v.0
    }
}

impl From<[f32; 1]> for Float {
    fn from(v: [f32; 1]) -> Self {
        Self(v[0])
    }
}

impl From<(f32,)> for Float {
    fn from(v: (f32,)) -> Self {
        Self(v.0)
    }
}

impl Neg for Float {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl Add for Float {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}
impl Add<f32> for Float {
    type Output = Self;
    fn add(self, rhs: f32) -> Self {
        Self(self.0 + rhs)
    }
}
impl Add<Float> for f32 {
    type Output = Float;
    fn add(self, rhs: Float) -> Float {
        Float(self + rhs.0)
    }
}
impl AddAssign for Float {
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}
impl AddAssign<f32> for Float {
    fn add_assign(&mut self, rhs: f32) {
        self.0 += rhs;
    }
}

impl Sub for Float {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }
}
impl Sub<f32> for Float {
    type Output = Self;
    fn sub(self, rhs: f32) -> Self {
        Self(self.0 - rhs)
    }
}
impl Sub<Float> for f32 {
    type Output = Float;
    fn sub(self, rhs: Float) -> Float {
        Float(self - rhs.0)
    }
}
impl SubAssign for Float {
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
    }
}
impl SubAssign<f32> for Float {
    fn sub_assign(&mut self, rhs: f32) {
        self.0 -= rhs;
    }
}

impl Mul for Float {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }
}
impl Mul<f32> for Float {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self(self.0 * rhs)
    }
}
impl Mul<Float> for f32 {
    type Output = Float;
    fn mul(self, rhs: Float) -> Float {
        Float(self * rhs.0)
    }
}
impl MulAssign for Float {
    fn mul_assign(&mut self, rhs: Self) {
        self.0 *= rhs.0;
    }
}
impl MulAssign<f32> for Float {
    fn mul_assign(&mut self, rhs: f32) {
        self.0 *= rhs;
    }
}

impl Div for Float {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0)
    }
}
impl Div<f32> for Float {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        Self(self.0 / rhs)
    }
}
impl Div<Float> for f32 {
    type Output = Float;
    fn div(self, rhs: Float) -> Float {
        Float(self / rhs.0)
    }
}
impl DivAssign for Float {
    fn div_assign(&mut self, rhs: Self) {
        self.0 /= rhs.0;
    }
}
impl DivAssign<f32> for Float {
    fn div_assign(&mut self, rhs: f32) {
        self.0 /= rhs;
    }
}

/// 2-component `f32` vector (`vec2f` in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Float2 {
    pub x: f32,
    pub y: f32,
}

/// Alias for [`Float2`].
pub type Vec2 = Float2;

impl Float2 {
    /// Construct a [`Float2`] from `x` and `y` components.
    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// Euclidean length of this vector.
    pub fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y).sqrt()
    }

    /// Unit-length vector in the same direction (or zero vector if length is `0`).
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 0.0 {
            self / len
        } else {
            Self::default()
        }
    }

    /// Dot product with `other`.
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y
    }

    /// Convert to `[x, y]`.
    pub fn to_array(self) -> [f32; 2] {
        [self.x, self.y]
    }
}

impl From<f32> for Float2 {
    fn from(v: f32) -> Self {
        Self { x: v, y: v }
    }
}
impl From<[f32; 2]> for Float2 {
    fn from(v: [f32; 2]) -> Self {
        Self { x: v[0], y: v[1] }
    }
}
impl From<Float2> for [f32; 2] {
    fn from(v: Float2) -> Self {
        [v.x, v.y]
    }
}
impl From<(f32, f32)> for Float2 {
    fn from(v: (f32, f32)) -> Self {
        Self { x: v.0, y: v.1 }
    }
}
impl From<Float2> for (f32, f32) {
    fn from(v: Float2) -> Self {
        (v.x, v.y)
    }
}

impl Neg for Float2 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

impl Add for Float2 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}
impl Add<f32> for Float2 {
    type Output = Self;
    fn add(self, rhs: f32) -> Self {
        Self::new(self.x + rhs, self.y + rhs)
    }
}
impl Add<Float2> for f32 {
    type Output = Float2;
    fn add(self, rhs: Float2) -> Float2 {
        Float2::new(self + rhs.x, self + rhs.y)
    }
}
impl AddAssign for Float2 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}
impl AddAssign<f32> for Float2 {
    fn add_assign(&mut self, rhs: f32) {
        self.x += rhs;
        self.y += rhs;
    }
}

impl Sub for Float2 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}
impl Sub<f32> for Float2 {
    type Output = Self;
    fn sub(self, rhs: f32) -> Self {
        Self::new(self.x - rhs, self.y - rhs)
    }
}
impl Sub<Float2> for f32 {
    type Output = Float2;
    fn sub(self, rhs: Float2) -> Float2 {
        Float2::new(self - rhs.x, self - rhs.y)
    }
}
impl SubAssign for Float2 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}
impl SubAssign<f32> for Float2 {
    fn sub_assign(&mut self, rhs: f32) {
        self.x -= rhs;
        self.y -= rhs;
    }
}

impl Mul for Float2 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y)
    }
}
impl Mul<f32> for Float2 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}
impl Mul<Float2> for f32 {
    type Output = Float2;
    fn mul(self, rhs: Float2) -> Float2 {
        Float2::new(self * rhs.x, self * rhs.y)
    }
}
impl MulAssign for Float2 {
    fn mul_assign(&mut self, rhs: Self) {
        self.x *= rhs.x;
        self.y *= rhs.y;
    }
}
impl MulAssign<f32> for Float2 {
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
    }
}

impl Div for Float2 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self::new(self.x / rhs.x, self.y / rhs.y)
    }
}
impl Div<f32> for Float2 {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs)
    }
}
impl Div<Float2> for f32 {
    type Output = Float2;
    fn div(self, rhs: Float2) -> Float2 {
        Float2::new(self / rhs.x, self / rhs.y)
    }
}
impl DivAssign for Float2 {
    fn div_assign(&mut self, rhs: Self) {
        self.x /= rhs.x;
        self.y /= rhs.y;
    }
}
impl DivAssign<f32> for Float2 {
    fn div_assign(&mut self, rhs: f32) {
        self.x /= rhs;
        self.y /= rhs;
    }
}

/// 3-component `f32` vector (`vec3f` in WGSL; padded to 16 bytes in GPU buffers).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Float3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// Alias for [`Float3`].
pub type Vec3 = Float3;

impl Float3 {
    /// Construct a [`Float3`] from `x`, `y`, and `z` components.
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Euclidean length of this vector.
    pub fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    /// Unit-length vector in the same direction (or zero vector if length is `0`).
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 0.0 {
            self / len
        } else {
            Self::default()
        }
    }

    /// Dot product with `other`.
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Cross product `self × other`.
    pub fn cross(self, other: Self) -> Self {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }

    /// Convert to `[x, y, z]`.
    pub fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
}

impl From<f32> for Float3 {
    fn from(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }
}
impl From<[f32; 3]> for Float3 {
    fn from(v: [f32; 3]) -> Self {
        Self {
            x: v[0],
            y: v[1],
            z: v[2],
        }
    }
}
impl From<Float3> for [f32; 3] {
    fn from(v: Float3) -> Self {
        [v.x, v.y, v.z]
    }
}
impl From<(f32, f32, f32)> for Float3 {
    fn from(v: (f32, f32, f32)) -> Self {
        Self {
            x: v.0,
            y: v.1,
            z: v.2,
        }
    }
}
impl From<Float3> for (f32, f32, f32) {
    fn from(v: Float3) -> Self {
        (v.x, v.y, v.z)
    }
}

impl Neg for Float3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Add for Float3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}
impl Add<f32> for Float3 {
    type Output = Self;
    fn add(self, rhs: f32) -> Self {
        Self::new(self.x + rhs, self.y + rhs, self.z + rhs)
    }
}
impl Add<Float3> for f32 {
    type Output = Float3;
    fn add(self, rhs: Float3) -> Float3 {
        Float3::new(self + rhs.x, self + rhs.y, self + rhs.z)
    }
}
impl AddAssign for Float3 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}
impl AddAssign<f32> for Float3 {
    fn add_assign(&mut self, rhs: f32) {
        self.x += rhs;
        self.y += rhs;
        self.z += rhs;
    }
}

impl Sub for Float3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}
impl Sub<f32> for Float3 {
    type Output = Self;
    fn sub(self, rhs: f32) -> Self {
        Self::new(self.x - rhs, self.y - rhs, self.z - rhs)
    }
}
impl Sub<Float3> for f32 {
    type Output = Float3;
    fn sub(self, rhs: Float3) -> Float3 {
        Float3::new(self - rhs.x, self - rhs.y, self - rhs.z)
    }
}
impl SubAssign for Float3 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}
impl SubAssign<f32> for Float3 {
    fn sub_assign(&mut self, rhs: f32) {
        self.x -= rhs;
        self.y -= rhs;
        self.z -= rhs;
    }
}

impl Mul for Float3 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
    }
}
impl Mul<f32> for Float3 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}
impl Mul<Float3> for f32 {
    type Output = Float3;
    fn mul(self, rhs: Float3) -> Float3 {
        Float3::new(self * rhs.x, self * rhs.y, self * rhs.z)
    }
}
impl MulAssign for Float3 {
    fn mul_assign(&mut self, rhs: Self) {
        self.x *= rhs.x;
        self.y *= rhs.y;
        self.z *= rhs.z;
    }
}
impl MulAssign<f32> for Float3 {
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
        self.z *= rhs;
    }
}

impl Div for Float3 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self::new(self.x / rhs.x, self.y / rhs.y, self.z / rhs.z)
    }
}
impl Div<f32> for Float3 {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}
impl Div<Float3> for f32 {
    type Output = Float3;
    fn div(self, rhs: Float3) -> Float3 {
        Float3::new(self / rhs.x, self / rhs.y, self / rhs.z)
    }
}
impl DivAssign for Float3 {
    fn div_assign(&mut self, rhs: Self) {
        self.x /= rhs.x;
        self.y /= rhs.y;
        self.z /= rhs.z;
    }
}
impl DivAssign<f32> for Float3 {
    fn div_assign(&mut self, rhs: f32) {
        self.x /= rhs;
        self.y /= rhs;
        self.z /= rhs;
    }
}

/// 4-component `f32` vector (`vec4f` in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Float4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

/// Alias for [`Float4`].
pub type Vec4 = Float4;

impl Float4 {
    /// Construct a [`Float4`] from `x`, `y`, `z`, and `w` components.
    pub fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Euclidean length of this vector.
    pub fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt()
    }

    /// Unit-length vector in the same direction (or zero vector if length is `0`).
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 0.0 {
            self / len
        } else {
            Self::default()
        }
    }

    /// Dot product with `other`.
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z + self.w * other.w
    }

    /// Convert to `[x, y, z, w]`.
    pub fn to_array(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }
}

impl From<f32> for Float4 {
    fn from(v: f32) -> Self {
        Self {
            x: v,
            y: v,
            z: v,
            w: v,
        }
    }
}
impl From<[f32; 4]> for Float4 {
    fn from(v: [f32; 4]) -> Self {
        Self {
            x: v[0],
            y: v[1],
            z: v[2],
            w: v[3],
        }
    }
}
impl From<Float4> for [f32; 4] {
    fn from(v: Float4) -> Self {
        [v.x, v.y, v.z, v.w]
    }
}
impl From<(f32, f32, f32, f32)> for Float4 {
    fn from(v: (f32, f32, f32, f32)) -> Self {
        Self {
            x: v.0,
            y: v.1,
            z: v.2,
            w: v.3,
        }
    }
}
impl From<Float4> for (f32, f32, f32, f32) {
    fn from(v: Float4) -> Self {
        (v.x, v.y, v.z, v.w)
    }
}

impl Neg for Float4 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, -self.w)
    }
}

impl Add for Float4 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(
            self.x + rhs.x,
            self.y + rhs.y,
            self.z + rhs.z,
            self.w + rhs.w,
        )
    }
}
impl Add<f32> for Float4 {
    type Output = Self;
    fn add(self, rhs: f32) -> Self {
        Self::new(self.x + rhs, self.y + rhs, self.z + rhs, self.w + rhs)
    }
}
impl Add<Float4> for f32 {
    type Output = Float4;
    fn add(self, rhs: Float4) -> Float4 {
        Float4::new(self + rhs.x, self + rhs.y, self + rhs.z, self + rhs.w)
    }
}
impl AddAssign for Float4 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
        self.w += rhs.w;
    }
}
impl AddAssign<f32> for Float4 {
    fn add_assign(&mut self, rhs: f32) {
        self.x += rhs;
        self.y += rhs;
        self.z += rhs;
        self.w += rhs;
    }
}

impl Sub for Float4 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(
            self.x - rhs.x,
            self.y - rhs.y,
            self.z - rhs.z,
            self.w - rhs.w,
        )
    }
}
impl Sub<f32> for Float4 {
    type Output = Self;
    fn sub(self, rhs: f32) -> Self {
        Self::new(self.x - rhs, self.y - rhs, self.z - rhs, self.w - rhs)
    }
}
impl Sub<Float4> for f32 {
    type Output = Float4;
    fn sub(self, rhs: Float4) -> Float4 {
        Float4::new(self - rhs.x, self - rhs.y, self - rhs.z, self - rhs.w)
    }
}
impl SubAssign for Float4 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
        self.w -= rhs.w;
    }
}
impl SubAssign<f32> for Float4 {
    fn sub_assign(&mut self, rhs: f32) {
        self.x -= rhs;
        self.y -= rhs;
        self.z -= rhs;
        self.w -= rhs;
    }
}

impl Mul for Float4 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.x * rhs.x,
            self.y * rhs.y,
            self.z * rhs.z,
            self.w * rhs.w,
        )
    }
}
impl Mul<f32> for Float4 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs, self.w * rhs)
    }
}
impl Mul<Float4> for f32 {
    type Output = Float4;
    fn mul(self, rhs: Float4) -> Float4 {
        Float4::new(self * rhs.x, self * rhs.y, self * rhs.z, self * rhs.w)
    }
}
impl MulAssign for Float4 {
    fn mul_assign(&mut self, rhs: Self) {
        self.x *= rhs.x;
        self.y *= rhs.y;
        self.z *= rhs.z;
        self.w *= rhs.w;
    }
}
impl MulAssign<f32> for Float4 {
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
        self.z *= rhs;
        self.w *= rhs;
    }
}

impl Div for Float4 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self::new(
            self.x / rhs.x,
            self.y / rhs.y,
            self.z / rhs.z,
            self.w / rhs.w,
        )
    }
}
impl Div<f32> for Float4 {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs, self.w / rhs)
    }
}
impl Div<Float4> for f32 {
    type Output = Float4;
    fn div(self, rhs: Float4) -> Float4 {
        Float4::new(self / rhs.x, self / rhs.y, self / rhs.z, self / rhs.w)
    }
}
impl DivAssign for Float4 {
    fn div_assign(&mut self, rhs: Self) {
        self.x /= rhs.x;
        self.y /= rhs.y;
        self.z /= rhs.z;
        self.w /= rhs.w;
    }
}
impl DivAssign<f32> for Float4 {
    fn div_assign(&mut self, rhs: f32) {
        self.x /= rhs;
        self.y /= rhs;
        self.z /= rhs;
        self.w /= rhs;
    }
}

/// 2×2 column-major `f32` matrix (`mat2x2f` in WGSL; 16 bytes in GPU buffers).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Matrix2 {
    pub cols: [Float2; 2],
}

/// Alias for [`Matrix2`].
pub type Float2x2 = Matrix2;

impl Matrix2 {
    /// Construct a [`Matrix2`] from two column vectors (matching WGSL `mat2x2f(c0, c1)`).
    pub fn new(c0: Float2, c1: Float2) -> Self {
        Self { cols: [c0, c1] }
    }

    /// Return the 2×2 identity matrix.
    pub fn identity() -> Self {
        Self::new(Float2::new(1.0, 0.0), Float2::new(0.0, 1.0))
    }

    /// Return the transpose of this matrix.
    pub fn transpose(self) -> Self {
        Self::new(
            Float2::new(self.cols[0].x, self.cols[1].x),
            Float2::new(self.cols[0].y, self.cols[1].y),
        )
    }

    /// Convert to column-major `[[f32; 2]; 2]`.
    pub fn to_cols_array_2d(self) -> [[f32; 2]; 2] {
        [self.cols[0].to_array(), self.cols[1].to_array()]
    }
}

impl From<f32> for Matrix2 {
    fn from(diag: f32) -> Self {
        Self::new(Float2::new(diag, 0.0), Float2::new(0.0, diag))
    }
}
impl From<[Float2; 2]> for Matrix2 {
    fn from(cols: [Float2; 2]) -> Self {
        Self { cols }
    }
}
impl From<(Float2, Float2)> for Matrix2 {
    fn from(cols: (Float2, Float2)) -> Self {
        Self::new(cols.0, cols.1)
    }
}
impl From<[[f32; 2]; 2]> for Matrix2 {
    fn from(cols: [[f32; 2]; 2]) -> Self {
        Self::new(Float2::from(cols[0]), Float2::from(cols[1]))
    }
}
impl From<[f32; 4]> for Matrix2 {
    fn from(v: [f32; 4]) -> Self {
        Self::new(Float2::new(v[0], v[1]), Float2::new(v[2], v[3]))
    }
}

impl Mul<Float2> for Matrix2 {
    type Output = Float2;
    fn mul(self, rhs: Float2) -> Float2 {
        self.cols[0] * rhs.x + self.cols[1] * rhs.y
    }
}

impl Mul<Matrix2> for Matrix2 {
    type Output = Matrix2;
    fn mul(self, rhs: Matrix2) -> Matrix2 {
        Matrix2::new(self * rhs.cols[0], self * rhs.cols[1])
    }
}

/// 3×3 column-major `f32` matrix (`mat3x3f` in WGSL; columns 16-byte aligned, 48 bytes in GPU buffers).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Matrix3 {
    pub cols: [Float3; 3],
}

/// Alias for [`Matrix3`].
pub type Float3x3 = Matrix3;

impl Matrix3 {
    /// Construct a [`Matrix3`] from three column vectors (matching WGSL `mat3x3f(c0, c1, c2)`).
    pub fn new(c0: Float3, c1: Float3, c2: Float3) -> Self {
        Self { cols: [c0, c1, c2] }
    }

    /// Return the 3×3 identity matrix.
    pub fn identity() -> Self {
        Self::new(
            Float3::new(1.0, 0.0, 0.0),
            Float3::new(0.0, 1.0, 0.0),
            Float3::new(0.0, 0.0, 1.0),
        )
    }

    /// Return the transpose of this matrix.
    pub fn transpose(self) -> Self {
        Self::new(
            Float3::new(self.cols[0].x, self.cols[1].x, self.cols[2].x),
            Float3::new(self.cols[0].y, self.cols[1].y, self.cols[2].y),
            Float3::new(self.cols[0].z, self.cols[1].z, self.cols[2].z),
        )
    }

    /// Convert to column-major `[[f32; 3]; 3]`.
    pub fn to_cols_array_2d(self) -> [[f32; 3]; 3] {
        [
            self.cols[0].to_array(),
            self.cols[1].to_array(),
            self.cols[2].to_array(),
        ]
    }
}

impl From<f32> for Matrix3 {
    fn from(diag: f32) -> Self {
        Self::new(
            Float3::new(diag, 0.0, 0.0),
            Float3::new(0.0, diag, 0.0),
            Float3::new(0.0, 0.0, diag),
        )
    }
}
impl From<[Float3; 3]> for Matrix3 {
    fn from(cols: [Float3; 3]) -> Self {
        Self { cols }
    }
}
impl From<(Float3, Float3, Float3)> for Matrix3 {
    fn from(cols: (Float3, Float3, Float3)) -> Self {
        Self::new(cols.0, cols.1, cols.2)
    }
}
impl From<[[f32; 3]; 3]> for Matrix3 {
    fn from(cols: [[f32; 3]; 3]) -> Self {
        Self::new(
            Float3::from(cols[0]),
            Float3::from(cols[1]),
            Float3::from(cols[2]),
        )
    }
}
impl From<[f32; 9]> for Matrix3 {
    fn from(v: [f32; 9]) -> Self {
        Self::new(
            Float3::new(v[0], v[1], v[2]),
            Float3::new(v[3], v[4], v[5]),
            Float3::new(v[6], v[7], v[8]),
        )
    }
}

impl Mul<Float3> for Matrix3 {
    type Output = Float3;
    fn mul(self, rhs: Float3) -> Float3 {
        self.cols[0] * rhs.x + self.cols[1] * rhs.y + self.cols[2] * rhs.z
    }
}

impl Mul<Matrix3> for Matrix3 {
    type Output = Matrix3;
    fn mul(self, rhs: Matrix3) -> Matrix3 {
        Matrix3::new(self * rhs.cols[0], self * rhs.cols[1], self * rhs.cols[2])
    }
}

/// 4×4 column-major `f32` matrix (`mat4x4f` in WGSL; 64 bytes in GPU buffers).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Matrix4 {
    pub cols: [Float4; 4],
}

/// Alias for [`Matrix4`].
pub type Float4x4 = Matrix4;

impl Matrix4 {
    /// Construct a [`Matrix4`] from four column vectors (matching WGSL `mat4x4f(c0, c1, c2, c3)`).
    pub fn new(c0: Float4, c1: Float4, c2: Float4, c3: Float4) -> Self {
        Self {
            cols: [c0, c1, c2, c3],
        }
    }

    /// Return the 4×4 identity matrix.
    pub fn identity() -> Self {
        Self::new(
            Float4::new(1.0, 0.0, 0.0, 0.0),
            Float4::new(0.0, 1.0, 0.0, 0.0),
            Float4::new(0.0, 0.0, 1.0, 0.0),
            Float4::new(0.0, 0.0, 0.0, 1.0),
        )
    }

    /// Return the transpose of this matrix.
    pub fn transpose(self) -> Self {
        Self::new(
            Float4::new(
                self.cols[0].x,
                self.cols[1].x,
                self.cols[2].x,
                self.cols[3].x,
            ),
            Float4::new(
                self.cols[0].y,
                self.cols[1].y,
                self.cols[2].y,
                self.cols[3].y,
            ),
            Float4::new(
                self.cols[0].z,
                self.cols[1].z,
                self.cols[2].z,
                self.cols[3].z,
            ),
            Float4::new(
                self.cols[0].w,
                self.cols[1].w,
                self.cols[2].w,
                self.cols[3].w,
            ),
        )
    }

    /// Convert to column-major `[[f32; 4]; 4]`.
    pub fn to_cols_array_2d(self) -> [[f32; 4]; 4] {
        [
            self.cols[0].to_array(),
            self.cols[1].to_array(),
            self.cols[2].to_array(),
            self.cols[3].to_array(),
        ]
    }
}

impl From<f32> for Matrix4 {
    fn from(diag: f32) -> Self {
        Self::new(
            Float4::new(diag, 0.0, 0.0, 0.0),
            Float4::new(0.0, diag, 0.0, 0.0),
            Float4::new(0.0, 0.0, diag, 0.0),
            Float4::new(0.0, 0.0, 0.0, diag),
        )
    }
}
impl From<[Float4; 4]> for Matrix4 {
    fn from(cols: [Float4; 4]) -> Self {
        Self { cols }
    }
}
impl From<(Float4, Float4, Float4, Float4)> for Matrix4 {
    fn from(cols: (Float4, Float4, Float4, Float4)) -> Self {
        Self::new(cols.0, cols.1, cols.2, cols.3)
    }
}
impl From<[[f32; 4]; 4]> for Matrix4 {
    fn from(cols: [[f32; 4]; 4]) -> Self {
        Self::new(
            Float4::from(cols[0]),
            Float4::from(cols[1]),
            Float4::from(cols[2]),
            Float4::from(cols[3]),
        )
    }
}
impl From<[f32; 16]> for Matrix4 {
    fn from(v: [f32; 16]) -> Self {
        Self::new(
            Float4::new(v[0], v[1], v[2], v[3]),
            Float4::new(v[4], v[5], v[6], v[7]),
            Float4::new(v[8], v[9], v[10], v[11]),
            Float4::new(v[12], v[13], v[14], v[15]),
        )
    }
}

impl Mul<Float4> for Matrix4 {
    type Output = Float4;
    fn mul(self, rhs: Float4) -> Float4 {
        self.cols[0] * rhs.x
            + self.cols[1] * rhs.y
            + self.cols[2] * rhs.z
            + self.cols[3] * rhs.w
    }
}

impl Mul<Matrix4> for Matrix4 {
    type Output = Matrix4;
    fn mul(self, rhs: Matrix4) -> Matrix4 {
        Matrix4::new(
            self * rhs.cols[0],
            self * rhs.cols[1],
            self * rhs.cols[2],
            self * rhs.cols[3],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_arithmetic_and_methods() {
        let a = Vec2::new(3.0, 4.0);
        assert_eq!(a.length(), 5.0);
        let n = a.normalize();
        assert!((n.x - 0.6).abs() < 1e-6);
        assert!((n.y - 0.8).abs() < 1e-6);
        assert_eq!(Vec2::default().normalize(), Vec2::default());
        assert_eq!(a.dot(Vec2::new(2.0, -1.0)), 2.0);
        assert_eq!(a + Vec2::from((1.0, 2.0)), Vec2::new(4.0, 6.0));
        assert_eq!(a * 2.0, Vec2::new(6.0, 8.0));
        assert_eq!(2.0 * a, Vec2::new(6.0, 8.0));

        let x = Vec3::new(1.0, 0.0, 0.0);
        let y = Vec3::new(0.0, 1.0, 0.0);
        assert_eq!(x.cross(y), Vec3::new(0.0, 0.0, 1.0));
        assert_eq!(Vec3::from([1.0, 2.0, 3.0]).dot(Vec3::from((4.0, 5.0, 6.0))), 32.0);

        let v4 = Vec4::from([1.0, 2.0, 3.0, 4.0]);
        assert_eq!(v4 / 2.0, Vec4::new(0.5, 1.0, 1.5, 2.0));
        assert_eq!(Float::from(2.5) + 1.5, Float::new(4.0));
    }

    #[test]
    fn matrix_identity_mul_and_transpose() {
        let m2 = Float2x2::new(Float2::new(1.0, 2.0), Float2::new(3.0, 4.0));
        assert_eq!(Matrix2::identity() * m2, m2);
        assert_eq!(m2 * Float2::new(1.0, 2.0), Float2::new(7.0, 10.0));
        assert_eq!(
            m2.transpose(),
            Matrix2::new(Float2::new(1.0, 3.0), Float2::new(2.0, 4.0))
        );

        let m3 = Float3x3::new(
            Float3::new(1.0, 2.0, 3.0),
            Float3::new(4.0, 5.0, 6.0),
            Float3::new(7.0, 8.0, 9.0),
        );
        assert_eq!(Matrix3::identity() * m3, m3);
        assert_eq!(m3.transpose().transpose(), m3);

        let m4 = Float4x4::new(
            Float4::new(1.0, 0.0, 0.0, 0.0),
            Float4::new(0.0, 1.0, 0.0, 0.0),
            Float4::new(0.0, 0.0, 1.0, 0.0),
            Float4::new(10.0, 20.0, 30.0, 1.0),
        );
        assert_eq!(Matrix4::identity() * m4, m4);
        assert_eq!(
            m4 * Float4::new(1.0, 2.0, 3.0, 1.0),
            Float4::new(11.0, 22.0, 33.0, 1.0)
        );
        assert_eq!(m4.transpose().transpose(), m4);
        assert_eq!(Matrix4::default(), Matrix4::from([0.0; 16]));
    }
}
