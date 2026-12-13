// =============================================================================
// Hipparchia Built-in WGSL Shader Library
//
// Automatically available inside every PixelShader. Unused functions are
// eliminated by the WGSL compiler.
//
// Third-party attributions (all MIT-licensed):
// - Simplex 2D/3D/4D and Classic Perlin 2D/3D noise ported from Ashima Arts /
//   Stefan Gustavson `webgl-noise` (MIT License):
//   Copyright (C) 2011 Ashima Arts / Stefan Gustavson
//   https://github.com/ashima/webgl-noise
// - Hash without Sine (`hash11`..`hash33`) ported from Dave Hoskins (MIT License):
//   Copyright (c) 2014 David Hoskins
//   https://www.shadertoy.com/view/4djSRW
// - 2D Signed Distance Functions and boolean/space operations ported from
//   Inigo Quilez (MIT License):
//   Copyright (c) Inigo Quilez
//   https://iquilezles.org/articles/distfunctions2d/
// =============================================================================

const _HP_PI: f32 = 3.14159265358979323846;
const _HP_TAU: f32 = 6.28318530717958647692;

// -----------------------------------------------------------------------------
// Hash helpers (Dave Hoskins — Hash without Sine, MIT). All return in [0, 1].
// -----------------------------------------------------------------------------

fn hash11(p_in: f32) -> f32 {
    var p = fract(p_in * 0.1031);
    p = p * (p + 33.33);
    p = p * (p + p);
    return fract(p);
}

fn hash21(p_in: vec2f) -> f32 {
    var p3 = fract(vec3f(p_in.x, p_in.y, p_in.x) * 0.1031);
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash31(p_in: vec3f) -> f32 {
    var p3 = fract(p_in * 0.1031);
    p3 = p3 + dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash12(p_in: f32) -> vec2f {
    var p3 = fract(vec3f(p_in) * vec3f(0.1031, 0.1030, 0.0973));
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn hash22(p_in: vec2f) -> vec2f {
    var p3 = fract(vec3f(p_in.x, p_in.y, p_in.x) * vec3f(0.1031, 0.1030, 0.0973));
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn hash32(p_in: vec3f) -> vec2f {
    var p3 = fract(p_in * vec3f(0.1031, 0.1030, 0.0973));
    p3 = p3 + dot(p3, p3.yxz + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn hash13(p_in: f32) -> vec3f {
    var p3 = fract(vec3f(p_in) * vec3f(0.1031, 0.1030, 0.0973));
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.xxy + p3.yzz) * p3.zyx);
}

fn hash23(p_in: vec2f) -> vec3f {
    var p3 = fract(vec3f(p_in.x, p_in.y, p_in.x) * vec3f(0.1031, 0.1030, 0.0973));
    p3 = p3 + dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yzz) * p3.zyx);
}

fn hash33(p_in: vec3f) -> vec3f {
    var p3 = fract(p_in * vec3f(0.1031, 0.1030, 0.0973));
    p3 = p3 + dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

// -----------------------------------------------------------------------------
// Internal Ashima / Gustavson webgl-noise helpers (MIT)
// -----------------------------------------------------------------------------

fn _hp_mod289_1(x: f32) -> f32 {
    return x - floor(x * (1.0 / 289.0)) * 289.0;
}

fn _hp_mod289_2(x: vec2f) -> vec2f {
    return x - floor(x * (1.0 / 289.0)) * 289.0;
}

fn _hp_mod289_3(x: vec3f) -> vec3f {
    return x - floor(x * (1.0 / 289.0)) * 289.0;
}

fn _hp_mod289_4(x: vec4f) -> vec4f {
    return x - floor(x * (1.0 / 289.0)) * 289.0;
}

fn _hp_permute_1(x: f32) -> f32 {
    return _hp_mod289_1(((x * 34.0) + 10.0) * x);
}

fn _hp_permute_3(x: vec3f) -> vec3f {
    return _hp_mod289_3(((x * 34.0) + 10.0) * x);
}

fn _hp_permute_4(x: vec4f) -> vec4f {
    return _hp_mod289_4(((x * 34.0) + 10.0) * x);
}

fn _hp_taylor_inv_sqrt_1(r: f32) -> f32 {
    return 1.79284291400159 - 0.85373472095314 * r;
}

fn _hp_taylor_inv_sqrt_4(r: vec4f) -> vec4f {
    return 1.79284291400159 - 0.85373472095314 * r;
}

fn _hp_fade2(t: vec2f) -> vec2f {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn _hp_fade3(t: vec3f) -> vec3f {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn _hp_grad4(j: f32, ip: vec4f) -> vec4f {
    let ones = vec4f(1.0, 1.0, 1.0, -1.0);
    let p_xyz = floor(fract(vec3f(j) * ip.xyz) * 7.0) * ip.z - 1.0;
    let p_w = 1.5 - dot(abs(p_xyz), ones.xyz);
    var p = vec4f(p_xyz, p_w);
    let s = vec4f(
        select(0.0, 1.0, p.x < 0.0),
        select(0.0, 1.0, p.y < 0.0),
        select(0.0, 1.0, p.z < 0.0),
        select(0.0, 1.0, p.w < 0.0),
    );
    let adj = p.xyz + (s.xyz * 2.0 - 1.0) * s.www;
    p = vec4f(adj, p.w);
    return p;
}

// -----------------------------------------------------------------------------
// Simplex noise 2D / 3D / 4D (Ashima Arts / Stefan Gustavson, MIT). Range [-1, 1].
// -----------------------------------------------------------------------------

fn simplex2d(v: vec2f) -> f32 {
    let C = vec4f(
        0.211324865405187,  // (3.0 - sqrt(3.0)) / 6.0
        0.366025403784439,  // 0.5 * (sqrt(3.0) - 1.0)
        -0.577350269189626, // -1.0 + 2.0 * C.x
        0.024390243902439,  // 1.0 / 41.0
    );
    // First corner
    var i = floor(v + dot(v, C.yy));
    let x0 = v - i + dot(i, C.xx);

    // Other corners
    let i1 = select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), x0.x > x0.y);
    var x12 = x0.xyxy + C.xxzz;
    x12 = vec4f(x12.xy - i1, x12.zw);

    // Permutations
    i = _hp_mod289_2(i);
    let p = _hp_permute_3(
        _hp_permute_3(i.y + vec3f(0.0, i1.y, 1.0)) + i.x + vec3f(0.0, i1.x, 1.0)
    );

    var m = max(
        vec3f(0.5) - vec3f(dot(x0, x0), dot(x12.xy, x12.xy), dot(x12.zw, x12.zw)),
        vec3f(0.0),
    );
    m = m * m;
    m = m * m;

    // Gradients
    let x = 2.0 * fract(p * C.www) - 1.0;
    let h = abs(x) - 0.5;
    let ox = floor(x + 0.5);
    let a0 = x - ox;

    m = m * (1.79284291400159 - 0.85373472095314 * (a0 * a0 + h * h));

    let g = vec3f(
        a0.x * x0.x + h.x * x0.y,
        a0.y * x12.x + h.y * x12.y,
        a0.z * x12.z + h.z * x12.w,
    );
    return clamp(130.0 * dot(m, g), -1.0, 1.0);
}

fn simplex3d(v: vec3f) -> f32 {
    let C = vec2f(1.0 / 6.0, 1.0 / 3.0);
    let D = vec4f(0.0, 0.5, 1.0, 2.0);

    // First corner
    var i = floor(v + dot(v, C.yyy));
    let x0 = v - i + dot(i, C.xxx);

    // Other corners
    let g = step(x0.yzx, x0.xyz);
    let l = 1.0 - g;
    let i1 = min(g.xyz, l.zxy);
    let i2 = max(g.xyz, l.zxy);

    let x1 = x0 - i1 + C.xxx;
    let x2 = x0 - i2 + C.yyy;
    let x3 = x0 - D.yyy;

    // Permutations
    i = _hp_mod289_3(i);
    let p = _hp_permute_4(
        _hp_permute_4(
            _hp_permute_4(i.z + vec4f(0.0, i1.z, i2.z, 1.0)) + i.y + vec4f(0.0, i1.y, i2.y, 1.0)
        ) + i.x + vec4f(0.0, i1.x, i2.x, 1.0)
    );

    // Gradients: 7x7 points over a square, mapped onto an octahedron
    let n_ = 0.142857142857; // 1.0 / 7.0
    let ns = n_ * D.wyz - D.xzx;

    let j = p - 49.0 * floor(p * ns.z * ns.z);
    let x_ = floor(j * ns.z);
    let y_ = floor(j - 7.0 * x_);

    let x = x_ * ns.x + ns.yyyy;
    let y = y_ * ns.x + ns.yyyy;
    let h = 1.0 - abs(x) - abs(y);

    let b0 = vec4f(x.xy, y.xy);
    let b1 = vec4f(x.zw, y.zw);

    let s0 = floor(b0) * 2.0 + 1.0;
    let s1 = floor(b1) * 2.0 + 1.0;
    let sh = -step(h, vec4f(0.0));

    let a0 = b0.xzyw + s0.xzyw * sh.xxyy;
    let a1 = b1.xzyw + s1.xzyw * sh.zzww;

    var p0 = vec3f(a0.xy, h.x);
    var p1 = vec3f(a0.zw, h.y);
    var p2 = vec3f(a1.xy, h.z);
    var p3 = vec3f(a1.zw, h.w);

    let norm = _hp_taylor_inv_sqrt_4(vec4f(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
    p0 = p0 * norm.x;
    p1 = p1 * norm.y;
    p2 = p2 * norm.z;
    p3 = p3 * norm.w;

    var m = max(
        vec4f(0.6) - vec4f(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)),
        vec4f(0.0),
    );
    m = m * m;
    return clamp(42.0 * dot(m * m, vec4f(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3))), -1.0, 1.0);
}

fn simplex4d(v: vec4f) -> f32 {
    let C = vec4f(
        0.138196601125011,  // (5 - sqrt(5)) / 20  G4
        0.276393202250021,  // 2 * G4
        0.414589803375032,  // 3 * G4
        -0.447213595499958, // -1 + 4 * G4
    );
    let F4 = 0.309016994374947451; // (sqrt(5) - 1) / 4

    // First corner
    let i = floor(v + dot(v, vec4f(F4)));
    let x0 = v - i + dot(i, C.xxxx);

    // Rank sorting originally contributed by Bill Licea-Kane, AMD
    let isX = step(x0.yzw, x0.xxx);
    let isYZ = step(x0.zww, x0.yyz);
    var i0 = vec4f(isX.x + isX.y + isX.z, 1.0 - isX.x, 1.0 - isX.y, 1.0 - isX.z);
    i0.y = i0.y + isYZ.x + isYZ.y;
    i0.z = i0.z + (1.0 - isYZ.x) + isYZ.z;
    i0.w = i0.w + (1.0 - isYZ.y) + (1.0 - isYZ.z);

    let i3 = clamp(i0, vec4f(0.0), vec4f(1.0));
    let i2 = clamp(i0 - 1.0, vec4f(0.0), vec4f(1.0));
    let i1 = clamp(i0 - 2.0, vec4f(0.0), vec4f(1.0));

    let x1 = x0 - i1 + C.xxxx;
    let x2 = x0 - i2 + C.yyyy;
    let x3 = x0 - i3 + C.zzzz;
    let x4 = x0 + C.wwww;

    // Permutations
    let im = _hp_mod289_4(i);
    let j0 = _hp_permute_1(_hp_permute_1(_hp_permute_1(_hp_permute_1(im.w) + im.z) + im.y) + im.x);
    let j1 = _hp_permute_4(
        _hp_permute_4(
            _hp_permute_4(
                _hp_permute_4(im.w + vec4f(i1.w, i2.w, i3.w, 1.0)) + im.z + vec4f(i1.z, i2.z, i3.z, 1.0)
            ) + im.y + vec4f(i1.y, i2.y, i3.y, 1.0)
        ) + im.x + vec4f(i1.x, i2.x, i3.x, 1.0)
    );

    // Gradients: 7x7x6 points over a cube, mapped onto a 4-cross polytope
    let ip = vec4f(1.0 / 294.0, 1.0 / 49.0, 1.0 / 7.0, 0.0);

    var p0 = _hp_grad4(j0, ip);
    var p1 = _hp_grad4(j1.x, ip);
    var p2 = _hp_grad4(j1.y, ip);
    var p3 = _hp_grad4(j1.z, ip);
    var p4 = _hp_grad4(j1.w, ip);

    let norm = _hp_taylor_inv_sqrt_4(vec4f(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
    p0 = p0 * norm.x;
    p1 = p1 * norm.y;
    p2 = p2 * norm.z;
    p3 = p3 * norm.w;
    p4 = p4 * _hp_taylor_inv_sqrt_1(dot(p4, p4));

    var m0 = max(vec3f(0.6) - vec3f(dot(x0, x0), dot(x1, x1), dot(x2, x2)), vec3f(0.0));
    var m1 = max(vec2f(0.6) - vec2f(dot(x3, x3), dot(x4, x4)), vec2f(0.0));
    m0 = m0 * m0;
    m1 = m1 * m1;
    let val = 49.0 * (
        dot(m0 * m0, vec3f(dot(p0, x0), dot(p1, x1), dot(p2, x2)))
        + dot(m1 * m1, vec2f(dot(p3, x3), dot(p4, x4)))
    );
    return clamp(val, -1.0, 1.0);
}

// -----------------------------------------------------------------------------
// Classic Perlin noise 2D / 3D (Ashima Arts / Stefan Gustavson, MIT). Range [-1, 1].
// -----------------------------------------------------------------------------

fn perlin2d(P: vec2f) -> f32 {
    var Pi = floor(P.xyxy) + vec4f(0.0, 0.0, 1.0, 1.0);
    let Pf = fract(P.xyxy) - vec4f(0.0, 0.0, 1.0, 1.0);
    Pi = _hp_mod289_4(Pi);
    let ix = Pi.xzxz;
    let iy = Pi.yyww;
    let fx = Pf.xzxz;
    let fy = Pf.yyww;

    let i = _hp_permute_4(_hp_permute_4(ix) + iy);

    var gx = fract(i * (1.0 / 41.0)) * 2.0 - 1.0;
    let gy = abs(gx) - 0.5;
    let tx = floor(gx + 0.5);
    gx = gx - tx;

    var g00 = vec2f(gx.x, gy.x);
    var g10 = vec2f(gx.y, gy.y);
    var g01 = vec2f(gx.z, gy.z);
    var g11 = vec2f(gx.w, gy.w);

    let norm = _hp_taylor_inv_sqrt_4(vec4f(dot(g00, g00), dot(g01, g01), dot(g10, g10), dot(g11, g11)));
    g00 = g00 * norm.x;
    g01 = g01 * norm.y;
    g10 = g10 * norm.z;
    g11 = g11 * norm.w;

    let n00 = dot(g00, vec2f(fx.x, fy.x));
    let n10 = dot(g10, vec2f(fx.y, fy.y));
    let n01 = dot(g01, vec2f(fx.z, fy.z));
    let n11 = dot(g11, vec2f(fx.w, fy.w));

    let fade_xy = _hp_fade2(Pf.xy);
    let n_x = mix(vec2f(n00, n01), vec2f(n10, n11), fade_xy.x);
    let n_xy = mix(n_x.x, n_x.y, fade_xy.y);
    return clamp(2.3 * n_xy, -1.0, 1.0);
}

fn perlin3d(P: vec3f) -> f32 {
    var Pi0 = floor(P);
    var Pi1 = Pi0 + vec3f(1.0);
    Pi0 = _hp_mod289_3(Pi0);
    Pi1 = _hp_mod289_3(Pi1);
    let Pf0 = fract(P);
    let Pf1 = Pf0 - vec3f(1.0);
    let ix = vec4f(Pi0.x, Pi1.x, Pi0.x, Pi1.x);
    let iy = vec4f(Pi0.y, Pi0.y, Pi1.y, Pi1.y);
    let iz0 = vec4f(Pi0.z);
    let iz1 = vec4f(Pi1.z);

    let ixy = _hp_permute_4(_hp_permute_4(ix) + iy);
    let ixy0 = _hp_permute_4(ixy + iz0);
    let ixy1 = _hp_permute_4(ixy + iz1);

    var gx0 = ixy0 * (1.0 / 7.0);
    let gy0 = fract(floor(gx0) * (1.0 / 7.0)) - 0.5;
    gx0 = fract(gx0);
    let gz0 = vec4f(0.5) - abs(gx0) - abs(gy0);
    let sz0 = step(gz0, vec4f(0.0));
    gx0 = gx0 - sz0 * (step(vec4f(0.0), gx0) - 0.5);
    let gy0_adj = gy0 - sz0 * (step(vec4f(0.0), gy0) - 0.5);

    var gx1 = ixy1 * (1.0 / 7.0);
    let gy1 = fract(floor(gx1) * (1.0 / 7.0)) - 0.5;
    gx1 = fract(gx1);
    let gz1 = vec4f(0.5) - abs(gx1) - abs(gy1);
    let sz1 = step(gz1, vec4f(0.0));
    gx1 = gx1 - sz1 * (step(vec4f(0.0), gx1) - 0.5);
    let gy1_adj = gy1 - sz1 * (step(vec4f(0.0), gy1) - 0.5);

    var g000 = vec3f(gx0.x, gy0_adj.x, gz0.x);
    var g100 = vec3f(gx0.y, gy0_adj.y, gz0.y);
    var g010 = vec3f(gx0.z, gy0_adj.z, gz0.z);
    var g110 = vec3f(gx0.w, gy0_adj.w, gz0.w);
    var g001 = vec3f(gx1.x, gy1_adj.x, gz1.x);
    var g101 = vec3f(gx1.y, gy1_adj.y, gz1.y);
    var g011 = vec3f(gx1.z, gy1_adj.z, gz1.z);
    var g111 = vec3f(gx1.w, gy1_adj.w, gz1.w);

    let norm0 = _hp_taylor_inv_sqrt_4(vec4f(dot(g000, g000), dot(g010, g010), dot(g100, g100), dot(g110, g110)));
    g000 = g000 * norm0.x;
    g010 = g010 * norm0.y;
    g100 = g100 * norm0.z;
    g110 = g110 * norm0.w;

    let norm1 = _hp_taylor_inv_sqrt_4(vec4f(dot(g001, g001), dot(g011, g011), dot(g101, g101), dot(g111, g111)));
    g001 = g001 * norm1.x;
    g011 = g011 * norm1.y;
    g101 = g101 * norm1.z;
    g111 = g111 * norm1.w;

    let n000 = dot(g000, Pf0);
    let n100 = dot(g100, vec3f(Pf1.x, Pf0.yz));
    let n010 = dot(g010, vec3f(Pf0.x, Pf1.y, Pf0.z));
    let n110 = dot(g110, vec3f(Pf1.xy, Pf0.z));
    let n001 = dot(g001, vec3f(Pf0.xy, Pf1.z));
    let n101 = dot(g101, vec3f(Pf1.x, Pf0.y, Pf1.z));
    let n011 = dot(g011, vec3f(Pf0.x, Pf1.yz));
    let n111 = dot(g111, Pf1);

    let fade_xyz = _hp_fade3(Pf0);
    let n_z = mix(vec4f(n000, n100, n010, n110), vec4f(n001, n101, n011, n111), fade_xyz.z);
    let n_yz = mix(n_z.xy, n_z.zw, fade_xyz.y);
    let n_xyz = mix(n_yz.x, n_yz.y, fade_xyz.x);
    return clamp(2.2 * n_xyz, -1.0, 1.0);
}

// -----------------------------------------------------------------------------
// Value noise 2D / 3D. Range [0, 1].
// -----------------------------------------------------------------------------

fn value_noise2d(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = _hp_fade2(f);
    let a = hash21(i + vec2f(0.0, 0.0));
    let b = hash21(i + vec2f(1.0, 0.0));
    let c = hash21(i + vec2f(0.0, 1.0));
    let d = hash21(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn value_noise3d(p: vec3f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = _hp_fade3(f);
    let n000 = hash31(i + vec3f(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3f(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3f(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3f(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3f(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3f(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3f(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3f(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

// -----------------------------------------------------------------------------
// Worley / cellular noise 2D / 3D. Returns vec2f(F1, F2) Euclidean distances.
// -----------------------------------------------------------------------------

fn worley2d(p: vec2f) -> vec2f {
    let n = floor(p);
    let f = fract(p);
    var d1: f32 = 8.0;
    var d2: f32 = 8.0;
    for (var y: i32 = -1; y <= 1; y = y + 1) {
        for (var x: i32 = -1; x <= 1; x = x + 1) {
            let g = vec2f(f32(x), f32(y));
            let o = hash22(n + g);
            let r = g + o - f;
            let d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    return vec2f(sqrt(d1), sqrt(d2));
}

fn worley3d(p: vec3f) -> vec2f {
    let n = floor(p);
    let f = fract(p);
    var d1: f32 = 8.0;
    var d2: f32 = 8.0;
    for (var z: i32 = -1; z <= 1; z = z + 1) {
        for (var y: i32 = -1; y <= 1; y = y + 1) {
            for (var x: i32 = -1; x <= 1; x = x + 1) {
                let g = vec3f(f32(x), f32(y), f32(z));
                let o = hash33(n + g);
                let r = g + o - f;
                let d = dot(r, r);
                if (d < d1) {
                    d2 = d1;
                    d1 = d;
                } else if (d < d2) {
                    d2 = d;
                }
            }
        }
    }
    return vec2f(sqrt(d1), sqrt(d2));
}

// -----------------------------------------------------------------------------
// Fractal sums, domain warp, and seamless looping noise
// -----------------------------------------------------------------------------

fn fbm2d(p: vec2f, octaves: i32, lacunarity: f32, gain: f32) -> f32 {
    let count = clamp(octaves, 1, 16);
    var sum: f32 = 0.0;
    var amp: f32 = 0.5;
    var freq: f32 = 1.0;
    var norm: f32 = 0.0;
    for (var i: i32 = 0; i < count; i = i + 1) {
        sum = sum + amp * simplex2d(p * freq);
        norm = norm + amp;
        freq = freq * lacunarity;
        amp = amp * gain;
    }
    return sum / max(norm, 1e-6);
}

fn fbm3d(p: vec3f, octaves: i32, lacunarity: f32, gain: f32) -> f32 {
    let count = clamp(octaves, 1, 16);
    var sum: f32 = 0.0;
    var amp: f32 = 0.5;
    var freq: f32 = 1.0;
    var norm: f32 = 0.0;
    for (var i: i32 = 0; i < count; i = i + 1) {
        sum = sum + amp * simplex3d(p * freq);
        norm = norm + amp;
        freq = freq * lacunarity;
        amp = amp * gain;
    }
    return sum / max(norm, 1e-6);
}

fn ridged2d(p: vec2f, octaves: i32, lacunarity: f32, gain: f32) -> f32 {
    let count = clamp(octaves, 1, 16);
    var sum: f32 = 0.0;
    var amp: f32 = 0.5;
    var freq: f32 = 1.0;
    var norm: f32 = 0.0;
    for (var i: i32 = 0; i < count; i = i + 1) {
        let r = 1.0 - abs(simplex2d(p * freq));
        sum = sum + amp * (r * r);
        norm = norm + amp;
        freq = freq * lacunarity;
        amp = amp * gain;
    }
    return sum / max(norm, 1e-6);
}

fn turbulence2d(p: vec2f, octaves: i32, lacunarity: f32, gain: f32) -> f32 {
    let count = clamp(octaves, 1, 16);
    var sum: f32 = 0.0;
    var amp: f32 = 0.5;
    var freq: f32 = 1.0;
    var norm: f32 = 0.0;
    for (var i: i32 = 0; i < count; i = i + 1) {
        sum = sum + amp * abs(simplex2d(p * freq));
        norm = norm + amp;
        freq = freq * lacunarity;
        amp = amp * gain;
    }
    return sum / max(norm, 1e-6);
}

fn domain_warp2d(p: vec2f, strength: f32, octaves: i32, lacunarity: f32, gain: f32) -> f32 {
    let q = vec2f(
        fbm2d(p + vec2f(0.0, 0.0), octaves, lacunarity, gain),
        fbm2d(p + vec2f(5.2, 1.3), octaves, lacunarity, gain),
    );
    return fbm2d(p + strength * q, octaves, lacunarity, gain);
}

fn simplex_loop2d(p: vec2f, progress: f32, radius: f32) -> f32 {
    let angle = progress * _HP_TAU;
    return simplex4d(vec4f(p.x, p.y, cos(angle) * radius, sin(angle) * radius));
}

fn fbm_loop2d(p: vec2f, progress: f32, radius: f32, octaves: i32, lacunarity: f32, gain: f32) -> f32 {
    let count = clamp(octaves, 1, 16);
    var sum: f32 = 0.0;
    var amp: f32 = 0.5;
    var freq: f32 = 1.0;
    var norm: f32 = 0.0;
    for (var i: i32 = 0; i < count; i = i + 1) {
        sum = sum + amp * simplex_loop2d(p * freq, progress, radius * freq);
        norm = norm + amp;
        freq = freq * lacunarity;
        amp = amp * gain;
    }
    return sum / max(norm, 1e-6);
}

// -----------------------------------------------------------------------------
// Math, coordinates, greyscale, and easing helpers
// -----------------------------------------------------------------------------

fn remap(value: f32, from_min: f32, from_max: f32, to_min: f32, to_max: f32) -> f32 {
    return to_min + (value - from_min) * (to_max - to_min) / (from_max - from_min);
}

fn rotate2d(p: vec2f, angle: f32) -> vec2f {
    let c = cos(angle);
    let s = sin(angle);
    return vec2f(c * p.x - s * p.y, s * p.x + c * p.y);
}

fn to_polar(p: vec2f) -> vec2f {
    return vec2f(length(p), atan2(p.y, p.x));
}

fn from_polar(polar: vec2f) -> vec2f {
    return vec2f(polar.x * cos(polar.y), polar.x * sin(polar.y));
}

fn pingpong(t: f32, length_val: f32) -> f32 {
    if (length_val <= 0.0) {
        return 0.0;
    }
    let span = 2.0 * length_val;
    let m = t - floor(t / span) * span;
    return length_val - abs(m - length_val);
}

fn luminance(color: vec3f) -> f32 {
    return dot(color, vec3f(0.299, 0.587, 0.114));
}

fn ease_in_quad(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    return t * t;
}

fn ease_out_quad(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    let u = 1.0 - t;
    return 1.0 - u * u;
}

fn ease_in_out_quad(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    let u = -2.0 * t + 2.0;
    return select(1.0 - 0.5 * u * u, 2.0 * t * t, t < 0.5);
}

fn ease_in_cubic(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    return t * t * t;
}

fn ease_out_cubic(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    let u = 1.0 - t;
    return 1.0 - u * u * u;
}

fn ease_in_out_cubic(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    let u = -2.0 * t + 2.0;
    return select(1.0 - 0.5 * u * u * u, 4.0 * t * t * t, t < 0.5);
}

fn ease_in_sine(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    return 1.0 - cos(t * _HP_PI * 0.5);
}

fn ease_out_sine(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    return sin(t * _HP_PI * 0.5);
}

fn ease_in_out_sine(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    return 0.5 * (1.0 - cos(_HP_PI * t));
}

fn ease_in_expo(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    return select(exp2(10.0 * (t - 1.0)), 0.0, t <= 0.0);
}

fn ease_out_expo(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    return select(1.0 - exp2(-10.0 * t), 1.0, t >= 1.0);
}

fn ease_in_out_expo(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    if (t <= 0.0) {
        return 0.0;
    }
    if (t >= 1.0) {
        return 1.0;
    }
    if (t < 0.5) {
        return 0.5 * exp2(20.0 * t - 10.0);
    }
    return 1.0 - 0.5 * exp2(-20.0 * t + 10.0);
}

// -----------------------------------------------------------------------------
// 2D Signed Distance Functions & Operations (Inigo Quilez, MIT)
// -----------------------------------------------------------------------------

fn sdf_circle(p: vec2f, radius: f32) -> f32 {
    return length(p) - radius;
}

fn sdf_box(p: vec2f, half_size: vec2f) -> f32 {
    let d = abs(p) - half_size;
    return length(max(d, vec2f(0.0))) + min(max(d.x, d.y), 0.0);
}

fn sdf_rounded_box(p: vec2f, half_size: vec2f, radius: f32) -> f32 {
    let r = min(radius, min(half_size.x, half_size.y));
    let q = abs(p) - half_size + vec2f(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2f(0.0))) - r;
}

fn sdf_segment(p: vec2f, a: vec2f, b: vec2f) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let denom = dot(ba, ba);
    if (denom <= 1e-12) {
        return length(pa);
    }
    let h = clamp(dot(pa, ba) / denom, 0.0, 1.0);
    return length(pa - ba * h);
}

fn sdf_ring(p: vec2f, radius: f32, thickness: f32) -> f32 {
    return abs(length(p) - radius) - thickness * 0.5;
}

// Hard booleans
fn sdf_union(d1: f32, d2: f32) -> f32 {
    return min(d1, d2);
}

fn sdf_intersect(d1: f32, d2: f32) -> f32 {
    return max(d1, d2);
}

fn sdf_subtract(d1: f32, d2: f32) -> f32 {
    return max(-d1, d2);
}

fn sdf_xor(d1: f32, d2: f32) -> f32 {
    return max(min(d1, d2), -max(d1, d2));
}

// Smooth booleans (k = blend radius; k <= 0 falls back to the hard boolean)
fn sdf_smooth_union(d1: f32, d2: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return min(d1, d2);
    }
    let h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return mix(d2, d1, h) - k * h * (1.0 - h);
}

fn sdf_smooth_union_exp(d1: f32, d2: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return min(d1, d2);
    }
    let m = min(d1, d2);
    return m - k * log2(exp2(-(d1 - m) / k) + exp2(-(d2 - m) / k));
}

fn sdf_smooth_intersect(d1: f32, d2: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return max(d1, d2);
    }
    let h = clamp(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return mix(d2, d1, h) + k * h * (1.0 - h);
}

fn sdf_smooth_subtract(d1: f32, d2: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return max(-d1, d2);
    }
    let h = clamp(0.5 - 0.5 * (d2 + d1) / k, 0.0, 1.0);
    return mix(d2, -d1, h) + k * h * (1.0 - h);
}

// Shaping
fn sdf_round(d: f32, radius: f32) -> f32 {
    return d - radius;
}

fn sdf_onion(d: f32, thickness: f32) -> f32 {
    return abs(d) - thickness;
}

// Distance -> 0..1 coverage mask (1 inside, 0 outside)
fn sdf_fill(d: f32, feather: f32) -> f32 {
    if (feather <= 0.0) {
        return select(0.0, 1.0, d <= 0.0);
    }
    return 1.0 - smoothstep(-feather, feather, d);
}

// 2D space operations
fn sdf_translate(p: vec2f, offset: vec2f) -> vec2f {
    return p - offset;
}

fn sdf_rotate(p: vec2f, angle: f32) -> vec2f {
    return rotate2d(p, -angle);
}

fn sdf_scale_point(p: vec2f, s: f32) -> vec2f {
    return p / max(abs(s), 1e-6);
}

fn sdf_scale_dist(d: f32, s: f32) -> f32 {
    return d * abs(s);
}

fn sdf_mirror_x(p: vec2f) -> vec2f {
    return vec2f(abs(p.x), p.y);
}

fn sdf_mirror_y(p: vec2f) -> vec2f {
    return vec2f(p.x, abs(p.y));
}

fn sdf_mirror(p: vec2f) -> vec2f {
    return abs(p);
}

fn sdf_repeat(p: vec2f, spacing: vec2f) -> vec2f {
    let rx = select(p.x - spacing.x * round(p.x / spacing.x), p.x, spacing.x == 0.0);
    let ry = select(p.y - spacing.y * round(p.y / spacing.y), p.y, spacing.y == 0.0);
    return vec2f(rx, ry);
}

fn sdf_repeat_limited(p: vec2f, spacing: vec2f, limit: vec2f) -> vec2f {
    let rx = select(p.x - spacing.x * clamp(round(p.x / spacing.x), -limit.x, limit.x), p.x, spacing.x == 0.0);
    let ry = select(p.y - spacing.y * clamp(round(p.y / spacing.y), -limit.y, limit.y), p.y, spacing.y == 0.0);
    return vec2f(rx, ry);
}

// -----------------------------------------------------------------------------
// Texture sampling & channel helpers (for bound Texture uniforms/bindings)
//
// Hipparchia textures pack:
//   .r = 128-level greyscale value in [0.0, 1.0]
//   .g = highlight flag (1.0 = highlighted, 0.0 = regular gray)
//   .b = 0.0 (reserved)
//   .a = alpha in [0.0, 1.0]
// -----------------------------------------------------------------------------

fn tex_sample(t: texture_2d<f32>, s: sampler, uv: vec2f) -> vec4f {
    return textureSampleLevel(t, s, uv, 0.0);
}

fn tex_load(t: texture_2d<f32>, coord: vec2u) -> vec4f {
    let dims = textureDimensions(t);
    let clamped = min(coord, dims - vec2u(1u, 1u));
    return textureLoad(t, vec2i(clamped), 0);
}

fn tex_gray(texel: vec4f) -> f32 {
    return texel.r;
}

fn tex_is_highlight(texel: vec4f) -> bool {
    return texel.g >= 0.5;
}

fn tex_alpha(texel: vec4f) -> f32 {
    return texel.a;
}

fn tex_size(t: texture_2d<f32>) -> vec2f {
    return vec2f(textureDimensions(t));
}

fn tex_pixel(gray: f32, highlighted: bool) -> vec4f {
    let g = round(clamp(gray, 0.0, 1.0) * 127.0) / 127.0;
    let h = select(0.0, 1.0, highlighted);
    return vec4f(g, h, 0.0, 1.0);
}

