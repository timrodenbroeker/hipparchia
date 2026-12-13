//! Post-process dithering: quantize every frame to 2..=16 gray levels, either
//! by error diffusion (Floyd-Steinberg) or ordered dithering (4x4 Bayer matrix
//! or 128x128 tileable blue-noise threshold map). The dithered canvas is what the
//! window shows and what the GIF records.

use crate::context::Context;
use crate::dither_blue_noise::{BLUE_NOISE_128, BLUE_NOISE_MASK, BLUE_NOISE_SIZE};

/// Dithering algorithm used by [`Context::dither`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DitherAlgorithm {
    /// Floyd-Steinberg error diffusion (scattered dots).
    Floyd = 0,
    /// Ordered dithering with a 4x4 Bayer matrix (regular pattern).
    Bayer = 1,
    /// Ordered dithering with a 128x128 tileable blue-noise threshold map (smooth, flicker-free animation).
    BlueNoise = 2,
}

impl DitherAlgorithm {
    /// Decode from the stable ABI discriminant.
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(DitherAlgorithm::Floyd),
            1 => Some(DitherAlgorithm::Bayer),
            2 => Some(DitherAlgorithm::BlueNoise),
            _ => None,
        }
    }
}

/// Per-draw dither tag stored in the renderer's per-pixel tag buffer and
/// encoded as a single `u8`:
/// - `0`: untagged (inherit global [`Context::dither`])
/// - `1`: explicitly off (keep full 128 gray levels)
/// - `0x20..=0x2e`: 4x4 Bayer with `2..=16` gray levels (`low 4 bits = colors - 2`)
/// - `0x30..=0x3e`: 128x128 BlueNoise with `2..=16` gray levels (`low 4 bits = colors - 2`)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DitherTag {
    /// Inherit the global [`Context::dither`] setting (if any).
    #[default]
    Untagged,
    /// Explicitly disable dithering for drawn pixels (keep full 128 gray levels).
    Off,
    /// Ordered 4x4 Bayer dithering with `2..=16` gray levels.
    Bayer(u8),
    /// Ordered 128x128 blue-noise dithering with `2..=16` gray levels.
    BlueNoise(u8),
}

impl DitherTag {
    /// Byte encoding for [`DitherTag::Untagged`].
    pub const UNTAGGED_BYTE: u8 = 0;
    /// Byte encoding for [`DitherTag::Off`].
    pub const OFF_BYTE: u8 = 1;
    const KIND_BAYER: u8 = 2;
    const KIND_BLUE_NOISE: u8 = 3;

    /// Encode into the 8-bit tag stored in the GPU and CPU per-pixel tag buffers.
    pub const fn encode(self) -> u8 {
        match self {
            DitherTag::Untagged => Self::UNTAGGED_BYTE,
            DitherTag::Off => Self::OFF_BYTE,
            DitherTag::Bayer(colors) => {
                let c = if colors < 2 {
                    2
                } else if colors > 16 {
                    16
                } else {
                    colors
                };
                (Self::KIND_BAYER << 4) | (c - 2)
            }
            DitherTag::BlueNoise(colors) => {
                let c = if colors < 2 {
                    2
                } else if colors > 16 {
                    16
                } else {
                    colors
                };
                (Self::KIND_BLUE_NOISE << 4) | (c - 2)
            }
        }
    }

    /// Decode an 8-bit tag read from the GPU or CPU per-pixel tag buffer.
    pub const fn decode(byte: u8) -> Self {
        match byte >> 4 {
            0 => {
                if byte == Self::OFF_BYTE {
                    DitherTag::Off
                } else {
                    DitherTag::Untagged
                }
            }
            Self::KIND_BAYER => {
                let low = byte & 0x0f;
                let colors = if low > 14 { 16 } else { low + 2 };
                DitherTag::Bayer(colors)
            }
            Self::KIND_BLUE_NOISE => {
                let low = byte & 0x0f;
                let colors = if low > 14 { 16 } else { low + 2 };
                DitherTag::BlueNoise(colors)
            }
            _ => DitherTag::Untagged,
        }
    }
}

impl Context {
    /// Enable dithering: quantize every frame to `colors` gray levels (clamped
    /// to 2..=16) using `algorithm`. Call once in `setup`; affects both the
    /// preview window and the exported GIF.
    pub fn dither(&mut self, algorithm: DitherAlgorithm, colors: u8) {
        self.dither = Some((algorithm, colors.clamp(2, 16)));
    }

    /// Shift the ordered dither threshold map (`Bayer` and `BlueNoise`) by
    /// `(x, y)` pixels with wraparound over the tile. Useful for keeping the
    /// dither pattern locked to scrolling or panning content. Ignored by
    /// `DitherAlgorithm::Floyd`.
    pub fn dither_offset(&mut self, x: i32, y: i32) {
        self.dither_offset = (x, y);
    }

    /// Set the per-draw ordered dither (`Bayer` or `BlueNoise`) and gray level
    /// count (`2..=16`, clamped) for shapes and draws emitted after this call.
    ///
    /// Persists across frames and is unaffected by [`Context::push`] /
    /// [`Context::pop`], mirroring [`Context::fill`] and [`Context::highlight`].
    /// `DitherAlgorithm::Floyd` is global-only: passing `Floyd` logs a one-time
    /// diagnostic and leaves the current per-draw dither unchanged.
    pub fn dither_for(&mut self, algorithm: DitherAlgorithm, colors: u8) {
        let clamped = colors.clamp(2, 16);
        match algorithm {
            DitherAlgorithm::Bayer => {
                self.dither_for = DitherTag::Bayer(clamped);
            }
            DitherAlgorithm::BlueNoise => {
                self.dither_for = DitherTag::BlueNoise(clamped);
            }
            DitherAlgorithm::Floyd => {
                if !self.dither_for_floyd_warned {
                    self.dither_for_floyd_warned = true;
                    self.report_diagnostic(
                        "dither_for: DitherAlgorithm::Floyd is global-only (use dither() instead); ignoring"
                            .to_string(),
                    );
                }
            }
        }
    }

    /// Explicitly disable dithering for subsequent draws so their pixels stay
    /// at full 128 gray levels even when global [`Context::dither`] is active.
    pub fn no_dither_for(&mut self) {
        self.dither_for = DitherTag::Off;
    }

    /// Clear the per-draw dither choice back to untagged so subsequent draws
    /// inherit the global [`Context::dither`] setting (if any).
    pub fn dither_for_reset(&mut self) {
        self.dither_for = DitherTag::Untagged;
    }
}

/// Default policy for issue #1: highlight pixels keep their exact spot color
/// untouched by dithering (in both preview and exported GIF). Flip to `false`
/// to dither highlight pixels as gray.
pub const PRESERVE_HIGHLIGHTS_IN_DITHER: bool = true;

/// Default policy for issue #1: when Floyd-Steinberg error would flow into a
/// masked highlight neighbor, redistribute it to the remaining in-bounds gray
/// neighbors with renormalized weights. Flip to `false` to drop that error.
pub const FLOYD_REDISTRIBUTE_HIGHLIGHT_ERROR: bool = true;

/// 4x4 Bayer threshold matrix (integer entries 0..=15).
const BAYER4: [[i32; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

/// Precompute the `colors` evenly spaced output gray levels in `0..=255`
/// (`colors` clamped to `2..=16`), matching `(k as f32 * step).round() as u8`.
/// Shared between CPU dithering and GPU dither uniforms so both paths use the
/// exact same quantization table.
pub(crate) fn quantization_palette(colors: u8) -> [u8; 16] {
    let levels = quantization_palette_levels(colors.clamp(2, 16));
    let mut palette = [0u8; 16];
    palette[..levels.len()].copy_from_slice(&levels);
    palette
}

/// Precompute all 15 quantization palettes for `colors in 2..=16` (indexed by
/// `colors - 2`). Used by both the CPU and GPU per-pixel `dither_for` paths.
pub(crate) fn quantization_palettes_2_to_16() -> [[u8; 16]; 15] {
    let mut tables = [[0u8; 16]; 15];
    for c in 2u8..=16 {
        tables[(c - 2) as usize] = quantization_palette(c);
    }
    tables
}

/// Pack [`quantization_palettes_2_to_16`] into 15 `vec4<u32>` rows (4 `u8`
/// entries per `u32`, little-endian) for the GPU ordered dither uniform table.
pub(crate) fn packed_quantization_palettes_u32() -> [[u32; 4]; 15] {
    let tables = quantization_palettes_2_to_16();
    let mut packed = [[0u32; 4]; 15];
    for (row, pal) in tables.iter().enumerate() {
        for (dst, chunk) in packed[row].iter_mut().zip(pal.as_chunks::<4>().0) {
            *dst = u32::from_le_bytes(*chunk);
        }
    }
    packed
}

/// Precompute `colors` evenly spaced output gray levels in `0..=255`
/// (`colors` clamped to `2..=128`), matching `(k as f32 * step).round() as u8`.
pub(crate) fn quantization_palette_levels(colors: u8) -> Vec<u8> {
    let count = colors.clamp(2, 128) as usize;
    let n = count - 1;
    let step = 255.0_f32 / n as f32;
    (0..count)
        .map(|k| (k as f32 * step).round() as u8)
        .collect()
}

/// Quantize an RGBA frame in place (gray value in r = g = b) to `colors`
/// evenly spaced levels in 0..=255. All pixels are treated as unmasked gray.
pub fn apply(pixels: &mut [u8], width: u32, height: u32, algorithm: DitherAlgorithm, colors: u8) {
    apply_with_mask_offset(pixels, None, width, height, algorithm, colors, (0, 0));
}

/// Like [`apply`], shifting ordered dither threshold-map lookups by `offset`
/// pixels (with wraparound). Ignored by [`DitherAlgorithm::Floyd`].
pub fn apply_with_offset(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    algorithm: DitherAlgorithm,
    colors: u8,
    offset: (i32, i32),
) {
    apply_with_mask_offset(pixels, None, width, height, algorithm, colors, offset);
}

/// Quantize an RGBA frame in place to `colors` evenly spaced gray levels in
/// 0..=255, leaving pixels marked in `highlight_mask` (`>= 128`) untouched at
/// their exact spot color.
///
/// Uses exact integer arithmetic shared with the GPU Bayer and BlueNoise
/// fragment passes and the Floyd-Steinberg compute pass so GPU and CPU outputs
/// match byte for byte.
pub fn apply_with_mask(
    pixels: &mut [u8],
    highlight_mask: Option<&[u8]>,
    width: u32,
    height: u32,
    algorithm: DitherAlgorithm,
    colors: u8,
) {
    apply_with_mask_offset(
        pixels,
        highlight_mask,
        width,
        height,
        algorithm,
        colors,
        (0, 0),
    );
}

/// Like [`apply_with_mask`], shifting ordered dither threshold-map lookups by
/// `offset` pixels (with wraparound). Ignored by [`DitherAlgorithm::Floyd`].
pub fn apply_with_mask_offset(
    pixels: &mut [u8],
    highlight_mask: Option<&[u8]>,
    width: u32,
    height: u32,
    algorithm: DitherAlgorithm,
    colors: u8,
    offset: (i32, i32),
) {
    apply_with_mask_levels(
        pixels,
        highlight_mask,
        width,
        height,
        algorithm,
        colors.clamp(2, 16),
        offset,
    );
}

/// Extended version of [`apply_with_mask_offset`] supporting `2..=128` gray levels
/// (used by GIF export optimization while keeping the sketch `dither()` API
/// clamped to `2..=16`).
pub(crate) fn apply_with_mask_levels(
    pixels: &mut [u8],
    highlight_mask: Option<&[u8]>,
    width: u32,
    height: u32,
    algorithm: DitherAlgorithm,
    colors: u8,
    offset: (i32, i32),
) {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return;
    }
    let colors = colors.clamp(2, 128);
    let n = (colors - 1) as i32;
    let palette = quantization_palette_levels(colors);

    let is_highlighted = |idx: usize| -> bool {
        PRESERVE_HIGHLIGHTS_IN_DITHER
            && highlight_mask
                .and_then(|m| m.get(idx))
                .is_some_and(|&v| v >= 128)
    };

    match algorithm {
        DitherAlgorithm::Bayer => {
            // Ordered 4x4 Bayer dithering: exact integer equivalent of
            // `nearest(px + ((b + 0.5)/16 - 0.5) * (255 / n))`.
            let ox = offset.0 as u32;
            let oy = offset.1 as u32;
            for y in 0..h {
                let ty = ((y as u32).wrapping_sub(oy) as usize) & 3;
                for x in 0..w {
                    let idx = y * w + x;
                    if is_highlighted(idx) {
                        continue;
                    }
                    let i = idx * 4;
                    let px = pixels[i] as i32;
                    let tx = ((x as u32).wrapping_sub(ox) as usize) & 3;
                    let b = BAYER4[ty][tx];
                    let num = 32 * px * n + 255 * (2 * b - 15) + 4080;
                    let k = if num <= 0 {
                        0
                    } else {
                        (num / 8160).min(n) as usize
                    };
                    let q = palette[k];
                    pixels[i] = q;
                    pixels[i + 1] = q;
                    pixels[i + 2] = q;
                }
            }
        }
        DitherAlgorithm::BlueNoise => {
            // Ordered 128x128 blue-noise dithering: exact integer equivalent of
            // `nearest(px + ((b + 0.5)/256 - 0.5) * (255 / n))`.
            let ox = offset.0 as u32;
            let oy = offset.1 as u32;
            for y in 0..h {
                let ty = ((y as u32).wrapping_sub(oy) as usize) & BLUE_NOISE_MASK;
                let row = ty * BLUE_NOISE_SIZE;
                for x in 0..w {
                    let idx = y * w + x;
                    if is_highlighted(idx) {
                        continue;
                    }
                    let i = idx * 4;
                    let px = pixels[i] as i32;
                    let tx = ((x as u32).wrapping_sub(ox) as usize) & BLUE_NOISE_MASK;
                    let b = BLUE_NOISE_128[row + tx] as i32;
                    let num = 512 * px * n + 255 * (2 * b + 1);
                    let k = (num / 130_560).min(n) as usize;
                    let q = palette[k];
                    pixels[i] = q;
                    pixels[i + 1] = q;
                    pixels[i + 2] = q;
                }
            }
        }
        DitherAlgorithm::Floyd => {
            apply_floyd_with_blocked(pixels, w, h, colors, &palette, is_highlighted);
        }
    }
}

fn apply_floyd_with_blocked(
    pixels: &mut [u8],
    w: usize,
    h: usize,
    colors: u8,
    palette: &[u8],
    is_blocked: impl Fn(usize) -> bool,
) {
    let n = (colors - 1) as i32;
    // Error diffusion on a gray copy (neighbors read updated values).
    // Blocked pixels (highlights or tagged dither_for regions) are skipped and
    // never receive or emit error.
    let mut gray = vec![0u8; w * h];
    let mut blocked = vec![false; w * h];
    for idx in 0..w * h {
        gray[idx] = pixels[idx * 4];
        blocked[idx] = is_blocked(idx);
    }
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if blocked[i] {
                continue;
            }
            let old = gray[i] as i32;
            let k = ((old * n + 127) / 255).clamp(0, n) as usize;
            let new = palette[k] as i32;
            let err = old - new;
            gray[i] = new as u8;

            // Floyd-Steinberg weights: right 7/16, left-down 3/16,
            // down 5/16, right-down 1/16.
            let right_in = x + 1 < w;
            let bl_in = y + 1 < h && x > 0;
            let down_in = y + 1 < h;
            let br_in = y + 1 < h && x + 1 < w;

            let right_g = right_in && !blocked[i + 1];
            let bl_g = bl_in && !blocked[i + w - 1];
            let down_g = down_in && !blocked[i + w];
            let br_g = br_in && !blocked[i + w + 1];

            let in_bounds_w = if right_in { 7 } else { 0 }
                + if bl_in { 3 } else { 0 }
                + if down_in { 5 } else { 0 }
                + if br_in { 1 } else { 0 };
            let gray_w = if right_g { 7 } else { 0 }
                + if bl_g { 3 } else { 0 }
                + if down_g { 5 } else { 0 }
                + if br_g { 1 } else { 0 };

            if gray_w == 0 {
                continue;
            }

            // When no in-bounds neighbor is blocked (or redistribution is
            // disabled), use standard denominator 16 (identical to classic
            // Floyd-Steinberg). Otherwise renormalize the blocked neighbor
            // weight(s) across the remaining in-bounds unblocked gray neighbors.
            let (num_scale, den) = if !FLOYD_REDISTRIBUTE_HIGHLIGHT_ERROR || gray_w == in_bounds_w {
                (1, 16)
            } else {
                (in_bounds_w, 16 * gray_w)
            };

            let diffuse = |val: u8, weight: i32| -> u8 {
                let g = val as i32;
                let total = (g * den + err * weight * num_scale).clamp(0, 255 * den);
                (total / den) as u8
            };

            if right_g {
                gray[i + 1] = diffuse(gray[i + 1], 7);
            }
            if bl_g {
                gray[i + w - 1] = diffuse(gray[i + w - 1], 3);
            }
            if down_g {
                gray[i + w] = diffuse(gray[i + w], 5);
            }
            if br_g {
                gray[i + w + 1] = diffuse(gray[i + w + 1], 1);
            }
        }
    }
    for idx in 0..w * h {
        if !blocked[idx] {
            pixels[idx * 4] = gray[idx];
            pixels[idx * 4 + 1] = gray[idx];
            pixels[idx * 4 + 2] = gray[idx];
        }
    }
}

/// Apply global and/or per-pixel (`dither_for`) dithering in place to an RGBA
/// frame. Matches the GPU dither pass in [`crate::renderer`] byte for byte.
///
/// - Pixels marked in `highlight_mask` (`>= 128`) are left untouched when
///   [`PRESERVE_HIGHLIGHTS_IN_DITHER`] is enabled.
/// - Tagged pixels (`dither_tags[idx] != 0`) apply their own ordered algorithm
///   (`Bayer` or `BlueNoise`) and gray count (`2..=16`), or remain at full 128
///   grays when tagged [`DitherTag::Off`].
/// - Untagged pixels (`dither_tags[idx] == 0`) use `global` (if `Some`).
/// - When `global` is `Floyd` and tagged regions are present, Floyd-Steinberg
///   treats tagged pixels like the highlight mask (no error crosses into or out
///   of them), and tagged ordered regions are dithered by their own choice.
#[allow(clippy::too_many_arguments)]
pub fn apply_with_mask_tags_offset(
    pixels: &mut [u8],
    highlight_mask: Option<&[u8]>,
    dither_tags: Option<&[u8]>,
    width: u32,
    height: u32,
    global: Option<(DitherAlgorithm, u8)>,
    offset: (i32, i32),
) {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return;
    }
    let has_tags = dither_tags.is_some_and(|t| t.iter().any(|&b| b != DitherTag::UNTAGGED_BYTE));
    if !has_tags {
        if let Some((algo, colors)) = global {
            apply_with_mask_offset(pixels, highlight_mask, width, height, algo, colors, offset);
        }
        return;
    }

    let is_highlighted = |idx: usize| -> bool {
        PRESERVE_HIGHLIGHTS_IN_DITHER
            && highlight_mask
                .and_then(|m| m.get(idx))
                .is_some_and(|&v| v >= 128)
    };
    let tag_byte = |idx: usize| -> u8 {
        dither_tags
            .and_then(|t| t.get(idx))
            .copied()
            .unwrap_or(DitherTag::UNTAGGED_BYTE)
    };

    // Pass 1 (if global is Floyd): diffuse error only across untagged non-highlight pixels.
    let global_ordered = match global {
        Some((DitherAlgorithm::Floyd, colors)) => {
            let clamped = colors.clamp(2, 16);
            let palette = quantization_palette(clamped);
            apply_floyd_with_blocked(pixels, w, h, clamped, &palette, |idx| {
                is_highlighted(idx) || tag_byte(idx) != DitherTag::UNTAGGED_BYTE
            });
            None
        }
        Some((DitherAlgorithm::Bayer, colors)) => Some(DitherTag::Bayer(colors.clamp(2, 16))),
        Some((DitherAlgorithm::BlueNoise, colors)) => {
            Some(DitherTag::BlueNoise(colors.clamp(2, 16)))
        }
        None => None,
    };

    // Pass 2 (or sole pass when global is not Floyd): per-pixel ordered dithering.
    let palettes = quantization_palettes_2_to_16();
    let ox = offset.0 as u32;
    let oy = offset.1 as u32;
    for y in 0..h {
        let by = ((y as u32).wrapping_sub(oy) as usize) & 3;
        let bny = ((y as u32).wrapping_sub(oy) as usize) & BLUE_NOISE_MASK;
        let bn_row = bny * BLUE_NOISE_SIZE;
        for x in 0..w {
            let idx = y * w + x;
            if is_highlighted(idx) {
                continue;
            }
            let effective = match DitherTag::decode(tag_byte(idx)) {
                DitherTag::Untagged => match global_ordered {
                    Some(t) => t,
                    None => continue,
                },
                DitherTag::Off => continue,
                other => other,
            };
            let i = idx * 4;
            let px = pixels[i] as i32;
            let q = match effective {
                DitherTag::Bayer(colors) => {
                    let n = (colors - 1) as i32;
                    let bx = ((x as u32).wrapping_sub(ox) as usize) & 3;
                    let b = BAYER4[by][bx];
                    let num = 32 * px * n + 255 * (2 * b - 15) + 4080;
                    let k = if num <= 0 {
                        0
                    } else {
                        (num / 8160).min(n) as usize
                    };
                    palettes[(colors - 2) as usize][k]
                }
                DitherTag::BlueNoise(colors) => {
                    let n = (colors - 1) as i32;
                    let bnx = ((x as u32).wrapping_sub(ox) as usize) & BLUE_NOISE_MASK;
                    let b = BLUE_NOISE_128[bn_row + bnx] as i32;
                    let num = 512 * px * n + 255 * (2 * b + 1);
                    let k = (num / 130_560).min(n) as usize;
                    palettes[(colors - 2) as usize][k]
                }
                DitherTag::Untagged | DitherTag::Off => continue,
            };
            pixels[i] = q;
            pixels[i + 1] = q;
            pixels[i + 2] = q;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: u32, h: u32, v: u8) -> Vec<u8> {
        vec![v; (w * h * 4) as usize]
    }

    fn gray_values(pixels: &[u8]) -> Vec<u8> {
        pixels.as_chunks::<4>().0.iter().map(|c| c[0]).collect()
    }

    #[test]
    fn bayer_two_colors_gives_binary_pattern() {
        let mut px = frame(16, 16, 128);
        apply(&mut px, 16, 16, DitherAlgorithm::Bayer, 2);
        let vals = gray_values(&px);
        assert!(vals.iter().all(|&v| v == 0 || v == 255));
        let white = vals.iter().filter(|&&v| v == 255).count();
        // mid gray 128 with step 255 -> roughly half the pixels white
        assert!(white > 16 * 16 / 4 && white < 3 * 16 * 16 / 4);
    }

    #[test]
    fn blue_noise_two_colors_gives_binary_pattern_and_preserves_endpoints() {
        let mut mid = frame(64, 64, 128);
        apply(&mut mid, 64, 64, DitherAlgorithm::BlueNoise, 2);
        let vals = gray_values(&mid);
        assert!(vals.iter().all(|&v| v == 0 || v == 255));
        let white = vals.iter().filter(|&&v| v == 255).count();
        // 128/255 ≈ 50.2% of 4096 pixels should be white.
        assert!(
            white > 1800 && white < 2300,
            "expected ~50% white pixels for mid gray, got {white}/4096"
        );

        let mut black = frame(64, 64, 0);
        apply(&mut black, 64, 64, DitherAlgorithm::BlueNoise, 2);
        assert!(gray_values(&black).iter().all(|&v| v == 0));

        let mut white_frame = frame(64, 64, 255);
        apply(&mut white_frame, 64, 64, DitherAlgorithm::BlueNoise, 2);
        assert!(gray_values(&white_frame).iter().all(|&v| v == 255));
    }

    #[test]
    fn floyd_two_colors_on_gradient_is_binary() {
        // horizontal gradient 0..255
        let (w, h) = (64u32, 8u32);
        let mut px = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                px[(y * w as usize + x) * 4] = (x as f32 * 255.0 / (w - 1) as f32) as u8;
            }
        }
        apply(&mut px, w, h, DitherAlgorithm::Floyd, 2);
        let vals = gray_values(&px);
        assert!(vals.iter().all(|&v| v == 0 || v == 255));
        assert!(vals.contains(&0) && vals.contains(&255)); // both ends used
    }

    #[test]
    fn sixteen_colors_stay_within_sixteen_levels() {
        let (w, h) = (32u32, 32u32);
        let mut base = vec![0u8; (w * h * 4) as usize];
        for i in 0..(w * h) as usize {
            base[i * 4] = (i as u32 % 256) as u8;
        }
        for algo in [
            DitherAlgorithm::Bayer,
            DitherAlgorithm::BlueNoise,
            DitherAlgorithm::Floyd,
        ] {
            let mut px = base.clone();
            apply(&mut px, w, h, algo, 16);
            let unique: std::collections::BTreeSet<u8> = gray_values(&px).into_iter().collect();
            assert!(
                unique.len() <= 16,
                "{algo:?} emitted {} unique levels",
                unique.len()
            );
        }
    }

    #[test]
    fn colors_are_clamped_to_2_16_and_from_u32_round_trips() {
        let mut h = Context::new(128, 128);
        h.dither(DitherAlgorithm::Floyd, 200);
        assert_eq!(h.dither, Some((DitherAlgorithm::Floyd, 16)));
        h.dither(DitherAlgorithm::Bayer, 1);
        assert_eq!(h.dither, Some((DitherAlgorithm::Bayer, 2)));
        h.dither(DitherAlgorithm::BlueNoise, 0);
        assert_eq!(h.dither, Some((DitherAlgorithm::BlueNoise, 2)));
        h.dither(DitherAlgorithm::BlueNoise, 99);
        assert_eq!(h.dither, Some((DitherAlgorithm::BlueNoise, 16)));

        assert_eq!(DitherAlgorithm::from_u32(0), Some(DitherAlgorithm::Floyd));
        assert_eq!(DitherAlgorithm::from_u32(1), Some(DitherAlgorithm::Bayer));
        assert_eq!(
            DitherAlgorithm::from_u32(2),
            Some(DitherAlgorithm::BlueNoise)
        );
        assert_eq!(DitherAlgorithm::from_u32(3), None);
    }

    /// Reference implementation of the original floating-point dithering formula
    /// (without highlight masking) to verify exact bit-for-bit compatibility.
    fn legacy_float_dither(
        pixels: &mut [u8],
        width: u32,
        height: u32,
        algorithm: DitherAlgorithm,
        colors: u8,
    ) {
        let colors = colors.clamp(2, 16) as usize;
        let step = 255.0 / (colors - 1) as f32;
        let nearest = |v: f32| -> u8 {
            let k = (v / step).round().clamp(0.0, (colors - 1) as f32) as usize;
            (k as f32 * step).round() as u8
        };
        let (w, h) = (width as usize, height as usize);
        match algorithm {
            DitherAlgorithm::Bayer => {
                for y in 0..h {
                    for x in 0..w {
                        let i = (y * w + x) * 4;
                        let t = (BAYER4[y % 4][x % 4] as f32 + 0.5) / 16.0;
                        let q = nearest(pixels[i] as f32 + (t - 0.5) * step);
                        pixels[i] = q;
                        pixels[i + 1] = q;
                        pixels[i + 2] = q;
                    }
                }
            }
            DitherAlgorithm::BlueNoise => {
                for y in 0..h {
                    for x in 0..w {
                        let i = (y * w + x) * 4;
                        let b = BLUE_NOISE_128
                            [(y % BLUE_NOISE_SIZE) * BLUE_NOISE_SIZE + (x % BLUE_NOISE_SIZE)];
                        let t = (b as f32 + 0.5) / 256.0;
                        let q = nearest(pixels[i] as f32 + (t - 0.5) * step);
                        pixels[i] = q;
                        pixels[i + 1] = q;
                        pixels[i + 2] = q;
                    }
                }
            }
            DitherAlgorithm::Floyd => {
                let mut gray = vec![0u8; w * h];
                for i in 0..w * h {
                    gray[i] = pixels[i * 4];
                }
                for y in 0..h {
                    for x in 0..w {
                        let i = y * w + x;
                        let old = gray[i] as f32;
                        let new = nearest(old);
                        let err = old - new as f32;
                        gray[i] = new;
                        if x + 1 < w {
                            gray[i + 1] =
                                (gray[i + 1] as f32 + err * 7.0 / 16.0).clamp(0.0, 255.0) as u8;
                        }
                        if y + 1 < h {
                            if x > 0 {
                                gray[i + w - 1] = (gray[i + w - 1] as f32 + err * 3.0 / 16.0)
                                    .clamp(0.0, 255.0)
                                    as u8;
                            }
                            gray[i + w] =
                                (gray[i + w] as f32 + err * 5.0 / 16.0).clamp(0.0, 255.0) as u8;
                            if x + 1 < w {
                                gray[i + w + 1] = (gray[i + w + 1] as f32 + err * 1.0 / 16.0)
                                    .clamp(0.0, 255.0)
                                    as u8;
                            }
                        }
                    }
                }
                for i in 0..w * h {
                    pixels[i * 4] = gray[i];
                    pixels[i * 4 + 1] = gray[i];
                    pixels[i * 4 + 2] = gray[i];
                }
            }
        }
    }

    #[test]
    fn integer_arithmetic_matches_legacy_float_exhaustively() {
        // Test every (colors, pixel_value, bayer_cell) combination for Bayer
        // and a full 256x16 ramp for Floyd across all color counts 2..=16.
        for colors in 2u8..=16 {
            let (w, h) = (256u32, 4u32);
            let mut input = vec![0u8; (w * h * 4) as usize];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    // Shift x by y so every pixel value sees all 4x4 Bayer positions
                    let v = ((x + y * 13) & 255) as u8;
                    let i = (y * w as usize + x) * 4;
                    input[i] = v;
                    input[i + 1] = v;
                    input[i + 2] = v;
                    input[i + 3] = 255;
                }
            }

            for algo in [
                DitherAlgorithm::Bayer,
                DitherAlgorithm::BlueNoise,
                DitherAlgorithm::Floyd,
            ] {
                let mut got = input.clone();
                let mut expected = input.clone();
                apply(&mut got, w, h, algo, colors);
                legacy_float_dither(&mut expected, w, h, algo, colors);
                assert_eq!(
                    got, expected,
                    "integer {algo:?} (colors={colors}) diverged from legacy float formula"
                );
            }
        }
    }

    #[test]
    fn blue_noise_integer_arithmetic_matches_float_exhaustively() {
        for colors in 2u8..=16 {
            let n = (colors - 1) as i32;
            let step = 255.0_f32 / n as f32;
            let palette = quantization_palette(colors);
            for px in 0..=255i32 {
                for b in 0..=255i32 {
                    let num = 512 * px * n + 255 * (2 * b + 1);
                    let k_int = (num / 130_560).min(n) as usize;
                    let q_int = palette[k_int];

                    let t = (b as f32 + 0.5) / 256.0;
                    let v = px as f32 + (t - 0.5) * step;
                    let k_flt = (v / step).round().clamp(0.0, n as f32) as usize;
                    let q_flt = (k_flt as f32 * step).round() as u8;

                    assert_eq!(
                        q_int, q_flt,
                        "BlueNoise integer vs float mismatch at colors={colors} px={px} b={b}"
                    );
                }
            }
        }
    }

    #[test]
    fn blue_noise_static_region_is_invariant_when_foreground_moves() {
        // Mirrors examples/dither.rs: static vertical gradient with a moving white circle.
        // Because ordered dithering depends only on each pixel's own value and map coordinate,
        // pixels outside the circle must never flicker or change between frames.
        let (w, h) = (128usize, 128usize);
        let render_scene = |circle_x: f32| -> Vec<u8> {
            let mut px = vec![0u8; w * h * 4];
            for y in 0..h {
                let level = ((y as f32 / h as f32) * 127.0) as u8;
                let g = ((level as f32 / 127.0) * 255.0 + 0.5).floor() as u8;
                for x in 0..w {
                    let dx = x as f32 + 0.5 - circle_x;
                    let dy = y as f32 + 0.5 - 64.0;
                    let val = if dx * dx + dy * dy <= 15.0 * 15.0 {
                        255
                    } else {
                        g
                    };
                    let i = (y * w + x) * 4;
                    px[i] = val;
                    px[i + 1] = val;
                    px[i + 2] = val;
                    px[i + 3] = 255;
                }
            }
            px
        };

        let frame_a_src = render_scene(30.0);
        let frame_b_src = render_scene(98.0);
        // Rows strictly below the circle (circle spans y in [49, 79]).
        let below_start = 84 * w * 4;

        for algo in [DitherAlgorithm::BlueNoise, DitherAlgorithm::Bayer] {
            for colors in [2u8, 3, 4, 8, 16] {
                let mut a = frame_a_src.clone();
                let mut b = frame_b_src.clone();
                apply(&mut a, w as u32, h as u32, algo, colors);
                apply(&mut b, w as u32, h as u32, algo, colors);
                assert_eq!(
                    &a[below_start..],
                    &b[below_start..],
                    "{algo:?} (colors={colors}) altered static gradient below moving circle"
                );
                // Rows strictly above the circle are also unchanged.
                assert_eq!(
                    &a[..44 * w * 4],
                    &b[..44 * w * 4],
                    "{algo:?} (colors={colors}) altered static gradient above moving circle"
                );
            }
        }

        // Sanity check: Floyd-Steinberg error diffusion DOES ripple into the
        // static gradient below the moving circle (the motivation for BlueNoise).
        let mut floyd_a = frame_a_src;
        let mut floyd_b = frame_b_src;
        apply(&mut floyd_a, w as u32, h as u32, DitherAlgorithm::Floyd, 3);
        apply(&mut floyd_b, w as u32, h as u32, DitherAlgorithm::Floyd, 3);
        assert_ne!(
            &floyd_a[below_start..],
            &floyd_b[below_start..],
            "expected Floyd-Steinberg error diffusion to alter gradient below moving circle"
        );
    }

    #[test]
    fn highlight_pixels_keep_exact_spot_color_and_block_error_bleed() {
        let (w, h) = (16u32, 16u32);
        let mut base = vec![0u8; (w * h * 4) as usize];
        let mut mask = vec![0u8; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * w as usize + x;
                let i = idx * 4;
                if (5..11).contains(&x) && (5..11).contains(&y) {
                    // Pure green spot color
                    base[i] = 0;
                    base[i + 1] = 255;
                    base[i + 2] = 0;
                    base[i + 3] = 255;
                    mask[idx] = 255;
                } else {
                    // Mid-gray ramp
                    let g = ((x * 16 + y) % 256) as u8;
                    base[i] = g;
                    base[i + 1] = g;
                    base[i + 2] = g;
                    base[i + 3] = 255;
                }
            }
        }

        for algo in [
            DitherAlgorithm::Bayer,
            DitherAlgorithm::BlueNoise,
            DitherAlgorithm::Floyd,
        ] {
            for colors in [2u8, 3, 4, 7, 16] {
                let mut px = base.clone();
                apply_with_mask(&mut px, Some(&mask), w, h, algo, colors);
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        let idx = y * w as usize + x;
                        let i = idx * 4;
                        if mask[idx] >= 128 {
                            assert_eq!(
                                &px[i..i + 4],
                                &[0, 255, 0, 255],
                                "highlight pixel ({x},{y}) altered by {algo:?} colors={colors}"
                            );
                        } else {
                            assert_eq!(px[i], px[i + 1], "gray pixel ({x},{y}) not achromatic");
                            assert_eq!(px[i + 1], px[i + 2], "gray pixel ({x},{y}) not achromatic");
                            assert_eq!(px[i + 3], 255);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn floyd_redistributes_error_at_highlight_border_and_never_bleeds_from_highlight() {
        // 3x2 grid:
        // Row 0: [gray(100), HIGHLIGHT(0,255,0), gray(100)]
        // Row 1: [gray(100), gray(100),          gray(100)]
        // With colors=2 (0 and 255):
        // Pixel (0,0) = 100 -> quantizes to 0, err = +100.
        // In-bounds neighbors of (0,0): right(1,0) [w=7, HIGHLIGHT], down(0,1) [w=5, gray], br(1,1) [w=1, gray].
        // in_bounds_w = 7 + 5 + 1 = 13; gray_w = 5 + 1 = 6.
        // Redistributed error to down(0,1): 100 * 5 * 13 / (16 * 6) = 6500 / 96 = 67.7 -> 100 + 67.7 = 167.
        // Redistributed error to br(1,1):   100 * 1 * 13 / (16 * 6) = 1300 / 96 = 13.5 -> 100 + 13.5 = 113.
        // Compare against dropping error: down(0,1) would only get 100 * 5 / 16 = 31 -> 131 (quantizes to 255? 131 > 127 -> 255 too).
        // Use gray(80) so drop gives 80 + 25 = 105 (quantizes to 0) while redistribute gives 80 + 54 = 134 (quantizes to 255)!
        let (w, h) = (3u32, 2u32);
        let mut px = vec![
            80, 80, 80, 255, 0, 255, 0, 255, 0, 0, 0, 255, 80, 80, 80, 255, 0, 0, 0, 255, 0, 0, 0,
            255,
        ];
        let mask = vec![0, 255, 0, 0, 0, 0];
        apply_with_mask(&mut px, Some(&mask), w, h, DitherAlgorithm::Floyd, 2);

        // Highlight pixel (1,0) untouched
        assert_eq!(&px[4..8], &[0, 255, 0, 255]);
        // Pixel (0,0) quantized to 0
        assert_eq!(&px[0..4], &[0, 0, 0, 255]);
        // Pixel (0,1) received redistributed error (80 + 54 = 134 -> quantizes to 255)
        assert_eq!(&px[12..16], &[255, 255, 255, 255]);
        // Pixel (2,0) right of highlight received zero error from highlight (stays 0)
        assert_eq!(&px[8..12], &[0, 0, 0, 255]);

        // Also test a gray pixel whose right, down, and br neighbors are ALL highlight:
        // error has nowhere to go and must be dropped cleanly without altering highlights.
        let mut surrounded = vec![
            80, 80, 80, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255,
        ];
        let mask2 = vec![0, 255, 255, 255];
        apply_with_mask(
            &mut surrounded,
            Some(&mask2),
            2,
            2,
            DitherAlgorithm::Floyd,
            2,
        );
        assert_eq!(&surrounded[0..4], &[0, 0, 0, 255]);
        assert_eq!(&surrounded[4..8], &[0, 0, 255, 255]);
        assert_eq!(&surrounded[8..12], &[0, 0, 255, 255]);
        assert_eq!(&surrounded[12..16], &[0, 0, 255, 255]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_and_cpu_dither_match_byte_for_byte_across_algos_colors_and_scenes() {
        use crate::color::HighlightColor;
        use crate::renderer::{
            render_frame_to_rgba, render_frame_to_rgba_cpu, with_test_device, Renderer,
        };

        with_test_device(|device, queue| {
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            // Scene 1: horizontal + vertical gray gradient
            // Scene 2: shapes + strokes
            // Scene 3: highlight rect + gray stroke + overlapping gray rect on top of a gradient
            // Scene 4: highlight circle + all 6 spot colors checked individually
            for algo in [
                DitherAlgorithm::Bayer,
                DitherAlgorithm::BlueNoise,
                DitherAlgorithm::Floyd,
            ] {
                for colors in [2u8, 3, 4, 7, 15, 16] {
                    // Scene A: gradient + highlight rect + gray stroke + overlapping gray rect
                    {
                        let mut h = Context::new(64, 64);
                        h.set_gpu(device.clone(), queue.clone());
                        h.dither(algo, colors);
                        h.no_stroke();
                        for y in 0..64 {
                            let level = (y * 2).min(127) as u8;
                            h.fill(level);
                            h.rect(0.0, y as f32, 64.0, 1.0);
                        }
                        // Highlight rect with gray stroke around it (stroke overwrites border -> gray!)
                        h.highlight(HighlightColor::Cyan);
                        h.stroke(64);
                        h.stroke_weight(2.0);
                        h.rect(12.0, 12.0, 32.0, 28.0);
                        // Gray rect drawn ON TOP of part of the highlight -> must clear mask & dither!
                        h.no_stroke();
                        h.fill(50);
                        h.rect(20.0, 20.0, 12.0, 12.0);

                        let frame = h.take_frame_commands();
                        let gpu = render_frame_to_rgba(
                            device,
                            queue,
                            &mut renderer,
                            (64, 64),
                            &frame,
                            h.images(),
                            h.buffers(),
                            h.textures(),
                        )
                        .expect("GPU render failed");
                        let (cpu, skipped) = render_frame_to_rgba_cpu((64, 64), &frame, h.images());
                        assert!(!skipped);
                        assert_eq!(
                            gpu, cpu,
                            "GPU vs CPU mismatch for {algo:?} colors={colors} (gradient + highlight + stroke + overlay)"
                        );

                        let px = |x: usize, y: usize| -> &[u8] {
                            let i = (y * 64 + x) * 4;
                            &gpu[i..i + 4]
                        };
                        // Interior highlight pixel (16, 16): exact Cyan #00ffff
                        assert_eq!(px(16, 16), &[0, 255, 255, 255]);
                        // Gray rect overlaid on highlight (26, 26): achromatic dithered gray
                        let ov = px(26, 26);
                        assert_eq!(ov[0], ov[1], "overlaid gray rect must be dithered gray");
                        assert_eq!(ov[1], ov[2], "overlaid gray rect must be dithered gray");
                        // Stroke pixel at rect edge (12, 20): achromatic dithered gray (not Cyan)
                        let st = px(12, 20);
                        assert_eq!(st[0], st[1], "stroke over highlight must be dithered gray");
                        assert_eq!(st[1], st[2], "stroke over highlight must be dithered gray");
                    }

                    // Scene B: horizontal ramp + vertical bars (no highlights)
                    {
                        let mut h = Context::new(48, 32);
                        h.set_gpu(device.clone(), queue.clone());
                        h.dither(algo, colors);
                        h.no_stroke();
                        for x in 0..48 {
                            let level = ((x * 127) / 47) as u8;
                            h.fill(level);
                            h.rect(x as f32, 0.0, 1.0, 32.0);
                        }
                        h.fill(90);
                        h.rect(8.0, 8.0, 16.0, 16.0);

                        let frame = h.take_frame_commands();
                        let gpu = render_frame_to_rgba(
                            device,
                            queue,
                            &mut renderer,
                            (48, 32),
                            &frame,
                            h.images(),
                            h.buffers(),
                            h.textures(),
                        )
                        .expect("GPU render failed");
                        let (cpu, _) = render_frame_to_rgba_cpu((48, 32), &frame, h.images());
                        assert_eq!(
                            gpu, cpu,
                            "GPU vs CPU mismatch for {algo:?} colors={colors} (horizontal ramp)"
                        );
                    }
                }
            }

            // Scene C: all 6 HighlightColors preserved identically on GPU and CPU
            let spot_cases = [
                (HighlightColor::Red, [255u8, 0, 0, 255]),
                (HighlightColor::Green, [0, 255, 0, 255]),
                (HighlightColor::Blue, [0, 0, 255, 255]),
                (HighlightColor::Yellow, [255, 255, 0, 255]),
                (HighlightColor::Magenta, [255, 0, 255, 255]),
                (HighlightColor::Cyan, [0, 255, 255, 255]),
            ];
            for (spot, expected_rgba) in spot_cases {
                for algo in [
                    DitherAlgorithm::Bayer,
                    DitherAlgorithm::BlueNoise,
                    DitherAlgorithm::Floyd,
                ] {
                    let mut h = Context::new(32, 32);
                    h.set_gpu(device.clone(), queue.clone());
                    h.dither(algo, 3);
                    h.background(60);
                    h.no_stroke();
                    h.highlight(spot);
                    h.circle(16.0, 16.0, 14.0);
                    let frame = h.take_frame_commands();
                    let gpu = render_frame_to_rgba(
                        device,
                        queue,
                        &mut renderer,
                        (32, 32),
                        &frame,
                        h.images(),
                        h.buffers(),
                        h.textures(),
                    )
                    .expect("GPU render failed");
                    let (cpu, _) = render_frame_to_rgba_cpu((32, 32), &frame, h.images());
                    assert_eq!(gpu, cpu, "GPU vs CPU mismatch for {spot:?} with {algo:?}");
                    let center = (16 * 32 + 16) * 4;
                    assert_eq!(
                        &gpu[center..center + 4],
                        &expected_rgba,
                        "{spot:?} center must keep exact spot color under {algo:?}"
                    );
                }
            }

            // Scene D: transparent + opaque image over highlight shape
            let mut png_bytes = Vec::new();
            {
                let mut img = ::image::RgbaImage::new(8, 8);
                for (x, y, p) in img.enumerate_pixels_mut() {
                    // Left half transparent (alpha=0), right half opaque gray (alpha=255)
                    let alpha = if x < 4 { 0 } else { 255 };
                    let v = ((x + y) * 16) as u8;
                    *p = ::image::Rgba([v, v, v, alpha]);
                }
                let mut cursor = std::io::Cursor::new(&mut png_bytes);
                img.write_to(&mut cursor, ::image::ImageFormat::Png)
                    .unwrap();
            }
            for algo in [
                DitherAlgorithm::Bayer,
                DitherAlgorithm::BlueNoise,
                DitherAlgorithm::Floyd,
            ] {
                let mut h = Context::new(32, 32);
                h.set_gpu(device.clone(), queue.clone());
                h.register_image_bytes("mem/half.png", &png_bytes).unwrap();
                h.dither(algo, 2);
                h.background(64);
                h.no_stroke();
                h.highlight(HighlightColor::Red);
                h.rect(4.0, 4.0, 24.0, 24.0);
                h.image_size("mem/half.png", 8.0, 8.0, 16.0, 16.0);
                let frame = h.take_frame_commands();
                let gpu = render_frame_to_rgba(
                    device,
                    queue,
                    &mut renderer,
                    (32, 32),
                    &frame,
                    h.images(),
                    h.buffers(),
                    h.textures(),
                )
                .expect("GPU render failed");
                let (cpu, _) = render_frame_to_rgba_cpu((32, 32), &frame, h.images());
                // Transparent left half of image (10, 16) stays exact Red highlight!
                let trans = (16 * 32 + 10) * 4;
                assert_eq!(&gpu[trans..trans + 4], &[255, 0, 0, 255]);
                assert_eq!(&cpu[trans..trans + 4], &[255, 0, 0, 255]);
                // Opaque right half of image (20, 16) becomes dithered gray (0 or 255, achromatic)!
                let opq = (16 * 32 + 20) * 4;
                assert_eq!(gpu[opq], gpu[opq + 1]);
                assert_eq!(gpu[opq + 1], gpu[opq + 2]);
                assert_eq!(cpu[opq], cpu[opq + 1]);
                assert_eq!(cpu[opq + 1], cpu[opq + 2]);
            }

            // Scene E: 128x128 gradient + moving circle on GPU exercises the full 128x128
            // blue-noise map AND verifies GPU static region invariance + exact CPU parity.
            let render_moving_frame =
                |renderer: &mut Renderer, circle_x: f32| -> (Vec<u8>, Vec<u8>) {
                    let mut h = Context::new(128, 128);
                    h.set_gpu(device.clone(), queue.clone());
                    h.dither(DitherAlgorithm::BlueNoise, 3);
                    h.no_stroke();
                    for y in 0..128 {
                        let level = crate::map(y as f32, 0.0, 128.0, 0.0, 127.0) as u8;
                        h.fill(level);
                        h.rect(0.0, y as f32, 128.0, 1.0);
                    }
                    h.fill(127);
                    h.circle(circle_x, 64.0, 30.0);
                    let frame = h.take_frame_commands();
                    let gpu = render_frame_to_rgba(
                        device,
                        queue,
                        renderer,
                        (128, 128),
                        &frame,
                        h.images(),
                        h.buffers(),
                        h.textures(),
                    )
                    .expect("GPU render failed");
                    let (cpu, _) = render_frame_to_rgba_cpu((128, 128), &frame, h.images());
                    (gpu, cpu)
                };
            let (gpu_1, cpu_1) = render_moving_frame(&mut renderer, 30.0);
            let (gpu_2, cpu_2) = render_moving_frame(&mut renderer, 98.0);
            assert_eq!(
                gpu_1, cpu_1,
                "GPU vs CPU mismatch on 128x128 BlueNoise frame 1"
            );
            assert_eq!(
                gpu_2, cpu_2,
                "GPU vs CPU mismatch on 128x128 BlueNoise frame 2"
            );
            let below_start = 84 * 128 * 4;
            assert_eq!(
                &gpu_1[below_start..],
                &gpu_2[below_start..],
                "GPU BlueNoise altered static gradient below moving circle"
            );
        });
    }

    #[test]
    fn dither_offset_zero_is_identical_to_default_for_all_algorithms() {
        let (w, h) = (64u32, 64u32);
        let mut base = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let g = ((x * 3 + y * 5) & 255) as u8;
                let i = (y * w as usize + x) * 4;
                base[i] = g;
                base[i + 1] = g;
                base[i + 2] = g;
                base[i + 3] = 255;
            }
        }
        for algo in [
            DitherAlgorithm::Floyd,
            DitherAlgorithm::Bayer,
            DitherAlgorithm::BlueNoise,
        ] {
            for colors in [2u8, 3, 4, 8, 16] {
                let mut a = base.clone();
                let mut b = base.clone();
                apply(&mut a, w, h, algo, colors);
                apply_with_offset(&mut b, w, h, algo, colors, (0, 0));
                assert_eq!(
                    a, b,
                    "offset (0, 0) diverged from default apply for {algo:?} colors={colors}"
                );
            }
        }
    }

    #[test]
    fn dither_offset_moves_pattern_with_shifted_content_for_ordered_algos() {
        let (w, h) = (64usize, 64usize);
        // Smooth 2D gradient so every pixel exercises non-trivial thresholding.
        let sample_gray = |x: i32, y: i32| -> u8 {
            let gx = x.rem_euclid(64) * 3;
            let gy = y.rem_euclid(64) * 2;
            ((gx + gy) % 220 + 18) as u8
        };
        let build_canvas = |shift_x: i32, shift_y: i32| -> Vec<u8> {
            let mut px = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let g = sample_gray(x as i32 - shift_x, y as i32 - shift_y);
                    let i = (y * w + x) * 4;
                    px[i] = g;
                    px[i + 1] = g;
                    px[i + 2] = g;
                    px[i + 3] = 255;
                }
            }
            px
        };

        let base_src = build_canvas(0, 0);
        for algo in [DitherAlgorithm::BlueNoise, DitherAlgorithm::Bayer] {
            for colors in [2u8, 3, 4] {
                let mut base_dithered = base_src.clone();
                apply_with_offset(&mut base_dithered, w as u32, h as u32, algo, colors, (0, 0));

                for &(kx, ky) in &[(1, 0), (7, 0), (-5, 0), (13, -9), (-17, 11)] {
                    let shifted_src = build_canvas(kx, ky);
                    let mut shifted_with_offset = shifted_src.clone();
                    apply_with_offset(
                        &mut shifted_with_offset,
                        w as u32,
                        h as u32,
                        algo,
                        colors,
                        (kx, ky),
                    );

                    // Every overlapping pixel must carry the exact same dither dot
                    // after shifting both content and dither pattern by (kx, ky).
                    for y in 0..h as i32 {
                        let sy = y + ky;
                        if !(0..h as i32).contains(&sy) {
                            continue;
                        }
                        for x in 0..w as i32 {
                            let sx = x + kx;
                            if !(0..w as i32).contains(&sx) {
                                continue;
                            }
                            let bi = (y as usize * w + x as usize) * 4;
                            let si = (sy as usize * w + sx as usize) * 4;
                            assert_eq!(
                                &shifted_with_offset[si..si + 4],
                                &base_dithered[bi..bi + 4],
                                "{algo:?} colors={colors} shift=({kx},{ky}): pixel ({x},{y}) -> ({sx},{sy}) dither dot did not travel with content"
                            );
                        }
                    }

                    // Sanity check: without dither_offset, the shifted content's
                    // overlapping dots swim relative to the screen-fixed pattern.
                    let mut shifted_no_offset = shifted_src;
                    apply_with_offset(
                        &mut shifted_no_offset,
                        w as u32,
                        h as u32,
                        algo,
                        colors,
                        (0, 0),
                    );
                    let mut differs = false;
                    'check_swim: for y in 0..h as i32 {
                        let sy = y + ky;
                        if !(0..h as i32).contains(&sy) {
                            continue;
                        }
                        for x in 0..w as i32 {
                            let sx = x + kx;
                            if !(0..w as i32).contains(&sx) {
                                continue;
                            }
                            let bi = (y as usize * w + x as usize) * 4;
                            let si = (sy as usize * w + sx as usize) * 4;
                            if shifted_no_offset[si] != base_dithered[bi] {
                                differs = true;
                                break 'check_swim;
                            }
                        }
                    }
                    assert!(
                        differs,
                        "expected screen-fixed {algo:?} (colors={colors}, shift=({kx},{ky})) to differ from pattern-locked dither"
                    );
                }
            }
        }
    }

    #[test]
    fn floyd_ignores_dither_offset() {
        let (w, h) = (32u32, 32u32);
        let mut base = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let g = ((x * 7 + y * 3) & 255) as u8;
                let i = (y * w as usize + x) * 4;
                base[i] = g;
                base[i + 1] = g;
                base[i + 2] = g;
                base[i + 3] = 255;
            }
        }
        let mut expected = base.clone();
        apply(&mut expected, w, h, DitherAlgorithm::Floyd, 3);
        for offset in [(0, 0), (1, 0), (-7, 13), (128, -64), (i32::MIN, i32::MAX)] {
            let mut got = base.clone();
            apply_with_offset(&mut got, w, h, DitherAlgorithm::Floyd, 3, offset);
            assert_eq!(
                got, expected,
                "Floyd should ignore dither_offset {offset:?}"
            );
        }
    }

    #[test]
    fn dither_offset_wraps_at_tile_size_and_for_negative_values() {
        let (w, h) = (48u32, 48u32);
        let mut base = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let g = ((x * 4 + y * 5) % 210 + 20) as u8;
                let i = (y * w as usize + x) * 4;
                base[i] = g;
                base[i + 1] = g;
                base[i + 2] = g;
                base[i + 3] = 255;
            }
        }

        let run = |algo: DitherAlgorithm, off: (i32, i32)| -> Vec<u8> {
            let mut px = base.clone();
            apply_with_offset(&mut px, w, h, algo, 3, off);
            px
        };

        // Bayer wraps every 4 pixels.
        let bayer_0 = run(DitherAlgorithm::Bayer, (0, 0));
        for eq in [(4, 0), (0, 4), (-4, -8), (128, -128)] {
            assert_eq!(
                run(DitherAlgorithm::Bayer, eq),
                bayer_0,
                "Bayer offset {eq:?} should wrap to (0, 0)"
            );
        }
        let bayer_1_2 = run(DitherAlgorithm::Bayer, (1, 2));
        for eq in [(5, -2), (-3, 6), (1 - 400, 2 + 400)] {
            assert_eq!(
                run(DitherAlgorithm::Bayer, eq),
                bayer_1_2,
                "Bayer offset {eq:?} should wrap to (1, 2)"
            );
        }

        // BlueNoise wraps every 128 pixels.
        let bn_0 = run(DitherAlgorithm::BlueNoise, (0, 0));
        for eq in [(128, 0), (0, 128), (-128, -256), (512, -384)] {
            assert_eq!(
                run(DitherAlgorithm::BlueNoise, eq),
                bn_0,
                "BlueNoise offset {eq:?} should wrap to (0, 0)"
            );
        }
        let bn_neg = run(DitherAlgorithm::BlueNoise, (-1, -5));
        assert_eq!(
            run(DitherAlgorithm::BlueNoise, (127, 123)),
            bn_neg,
            "BlueNoise negative offset (-1, -5) should equal (127, 123)"
        );
        let bn_17_43 = run(DitherAlgorithm::BlueNoise, (17, 43));
        for eq in [(17 + 128, 43 - 128), (17 - 256, 43 + 384)] {
            assert_eq!(
                run(DitherAlgorithm::BlueNoise, eq),
                bn_17_43,
                "BlueNoise offset {eq:?} should wrap to (17, 43)"
            );
        }
        // Extreme i32 bounds wrap cleanly without overflow.
        let extreme = (i32::MIN, i32::MAX);
        let reduced = (extreme.0.rem_euclid(128), extreme.1.rem_euclid(128));
        for algo in [DitherAlgorithm::Bayer, DitherAlgorithm::BlueNoise] {
            assert_eq!(
                run(algo, extreme),
                run(algo, reduced),
                "{algo:?} extreme offset {extreme:?} should match reduced {reduced:?}"
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_and_cpu_dither_match_with_nonzero_offsets_and_highlights() {
        use crate::color::HighlightColor;
        use crate::renderer::{
            render_frame_to_rgba, render_frame_to_rgba_cpu, with_test_device, Renderer,
        };

        with_test_device(|device, queue| {
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            for algo in [
                DitherAlgorithm::Bayer,
                DitherAlgorithm::BlueNoise,
                DitherAlgorithm::Floyd,
            ] {
                for &(ox, oy) in &[(0, 0), (11, -7), (-135, 260), (i32::MIN, i32::MAX)] {
                    let mut h = Context::new(64, 64);
                    h.set_gpu(device.clone(), queue.clone());
                    h.dither(algo, 3);
                    h.dither_offset(ox, oy);
                    h.no_stroke();
                    for y in 0..64 {
                        let level = (y * 2).min(127) as u8;
                        h.fill(level);
                        h.rect(0.0, y as f32, 64.0, 1.0);
                    }
                    h.highlight(HighlightColor::Yellow);
                    h.rect(20.0, 20.0, 16.0, 16.0);

                    let frame = h.take_frame_commands();
                    let gpu = render_frame_to_rgba(
                        device,
                        queue,
                        &mut renderer,
                        (64, 64),
                        &frame,
                        h.images(),
                        h.buffers(),
                        h.textures(),
                    )
                    .expect("GPU render failed");
                    let (cpu, _) = render_frame_to_rgba_cpu((64, 64), &frame, h.images());
                    assert_eq!(
                        gpu, cpu,
                        "GPU vs CPU mismatch for {algo:?} with dither_offset({ox}, {oy})"
                    );
                    let hl = (28 * 64 + 28) * 4;
                    assert_eq!(
                        &gpu[hl..hl + 4],
                        &[255, 255, 0, 255],
                        "highlight pixel altered for {algo:?} with dither_offset({ox}, {oy})"
                    );
                }
            }

            // Verify on GPU that shifting a drawn gradient box by (k, 0) with
            // dither_offset(k, 0) produces the exact same dither dots on the box.
            for algo in [DitherAlgorithm::BlueNoise, DitherAlgorithm::Bayer] {
                let render_box = |renderer: &mut Renderer, shift_x: i32| -> Vec<u8> {
                    let mut h = Context::new(64, 32);
                    h.set_gpu(device.clone(), queue.clone());
                    h.dither(algo, 3);
                    h.dither_offset(shift_x, 0);
                    h.background(0);
                    h.no_stroke();
                    for x in 0..32 {
                        let level = (16 + x * 3).min(127) as u8;
                        h.fill(level);
                        h.rect((8 + shift_x + x) as f32, 4.0, 1.0, 24.0);
                    }
                    let frame = h.take_frame_commands();
                    render_frame_to_rgba(
                        device,
                        queue,
                        renderer,
                        (64, 32),
                        &frame,
                        h.images(),
                        h.buffers(),
                        h.textures(),
                    )
                    .expect("GPU render failed")
                };

                let frame_a = render_box(&mut renderer, 0);
                let frame_b = render_box(&mut renderer, 13);
                for y in 4..28usize {
                    for x in 0..32usize {
                        let ia = (y * 64 + (8 + x)) * 4;
                        let ib = (y * 64 + (8 + 13 + x)) * 4;
                        assert_eq!(
                            &frame_a[ia..ia + 4],
                            &frame_b[ib..ib + 4],
                            "GPU {algo:?} dither dot at box ({x},{y}) did not move with dither_offset(13, 0)"
                        );
                    }
                }
            }
        });
    }

    #[test]
    fn dither_tag_round_trips_and_clamps_colors() {
        assert_eq!(DitherTag::Untagged.encode(), 0);
        assert_eq!(DitherTag::decode(0), DitherTag::Untagged);
        assert_eq!(DitherTag::Off.encode(), 1);
        assert_eq!(DitherTag::decode(1), DitherTag::Off);

        for c in 2u8..=16 {
            let b = DitherTag::Bayer(c);
            assert_eq!(DitherTag::decode(b.encode()), b);
            let bn = DitherTag::BlueNoise(c);
            assert_eq!(DitherTag::decode(bn.encode()), bn);
            assert_ne!(b.encode(), bn.encode());
            assert_ne!(b.encode(), 0);
            assert_ne!(b.encode(), 1);
        }
        assert_eq!(
            DitherTag::decode(DitherTag::Bayer(0).encode()),
            DitherTag::Bayer(2)
        );
        assert_eq!(
            DitherTag::decode(DitherTag::BlueNoise(99).encode()),
            DitherTag::BlueNoise(16)
        );
    }

    #[test]
    fn dither_for_rejects_floyd_once_clamps_colors_and_mirrors_fill_scoping() {
        let mut h = Context::new(32, 32);
        h.enable_log_capture();
        assert_eq!(h.dither_for_config(), DitherTag::Untagged);

        // Valid ordered calls clamp colors to 2..=16.
        h.dither_for(DitherAlgorithm::Bayer, 1);
        assert_eq!(h.dither_for_config(), DitherTag::Bayer(2));
        h.dither_for(DitherAlgorithm::BlueNoise, 200);
        assert_eq!(h.dither_for_config(), DitherTag::BlueNoise(16));

        // Floyd is rejected without panicking, logs once, and keeps previous state.
        h.dither_for(DitherAlgorithm::Floyd, 4);
        h.dither_for(DitherAlgorithm::Floyd, 8);
        assert_eq!(h.dither_for_config(), DitherTag::BlueNoise(16));
        let logs = h.take_logs();
        assert_eq!(
            logs.len(),
            1,
            "expected exactly one Floyd warning: {logs:?}"
        );
        assert!(
            logs[0].contains("Floyd") && logs[0].contains("global-only"),
            "unexpected diagnostic: {}",
            logs[0]
        );

        // Unaffected by push/pop (mirrors fill/highlight/stroke).
        h.push();
        h.dither_for(DitherAlgorithm::Bayer, 5);
        h.pop();
        assert_eq!(h.dither_for_config(), DitherTag::Bayer(5));

        // Persists across frames (mirrors fill/highlight/stroke).
        h.rect(0.0, 0.0, 4.0, 4.0);
        let f1 = h.take_frame_commands();
        assert!(f1.has_dither_tags);
        assert_eq!(h.dither_for_config(), DitherTag::Bayer(5));
        h.rect(0.0, 0.0, 4.0, 4.0);
        let f2 = h.take_frame_commands();
        assert!(f2.has_dither_tags);

        // no_dither_for() sets explicit Off; dither_for_reset() returns to Untagged.
        h.no_dither_for();
        assert_eq!(h.dither_for_config(), DitherTag::Off);
        h.dither_for_reset();
        assert_eq!(h.dither_for_config(), DitherTag::Untagged);
        h.rect(0.0, 0.0, 4.0, 4.0);
        let f3 = h.take_frame_commands();
        assert!(!f3.has_dither_tags);
    }

    #[test]
    fn untagged_pixels_are_byte_identical_to_existing_global_dither() {
        let (w, h) = (48u32, 32u32);
        let mut base = vec![0u8; (w * h * 4) as usize];
        let mut mask = vec![0u8; (w * h) as usize];
        let empty_tags = vec![DitherTag::UNTAGGED_BYTE; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * w as usize + x;
                let i = idx * 4;
                if (16..24).contains(&x) && (8..16).contains(&y) {
                    base[i..i + 4].copy_from_slice(&[0, 255, 0, 255]);
                    mask[idx] = 255;
                } else {
                    let g = ((x * 5 + y * 7) & 255) as u8;
                    base[i..i + 4].copy_from_slice(&[g, g, g, 255]);
                }
            }
        }

        for algo in [
            DitherAlgorithm::Floyd,
            DitherAlgorithm::Bayer,
            DitherAlgorithm::BlueNoise,
        ] {
            for colors in [2u8, 3, 4, 7, 15, 16] {
                for offset in [(0, 0), (5, -9)] {
                    let mut legacy = base.clone();
                    let mut tagged = base.clone();
                    apply_with_mask_offset(&mut legacy, Some(&mask), w, h, algo, colors, offset);
                    apply_with_mask_tags_offset(
                        &mut tagged,
                        Some(&mask),
                        Some(&empty_tags),
                        w,
                        h,
                        Some((algo, colors)),
                        offset,
                    );
                    assert_eq!(
                        tagged, legacy,
                        "untagged pixels diverged for {algo:?} colors={colors} offset={offset:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn ordered_regions_have_no_seam_independent_color_counts_and_off_keeps_full_grays() {
        let (w, h) = (64usize, 32usize);
        let mut src = vec![0u8; w * h * 4];
        let mut tags = vec![DitherTag::UNTAGGED_BYTE; w * h];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let g = ((x * 3 + y * 5) % 240 + 8) as u8;
                src[idx * 4..idx * 4 + 4].copy_from_slice(&[g, g, g, 255]);
                tags[idx] = match x {
                    0..16 => DitherTag::Bayer(2).encode(),
                    16..32 => DitherTag::BlueNoise(5).encode(),
                    32..48 => DitherTag::Off.encode(),
                    _ => DitherTag::Untagged.encode(),
                };
            }
        }

        let offset = (7, -3);
        let mut mixed = src.clone();
        apply_with_mask_tags_offset(
            &mut mixed,
            None,
            Some(&tags),
            w as u32,
            h as u32,
            Some((DitherAlgorithm::Bayer, 4)),
            offset,
        );

        let mut ref_bayer2 = src.clone();
        apply_with_offset(
            &mut ref_bayer2,
            w as u32,
            h as u32,
            DitherAlgorithm::Bayer,
            2,
            offset,
        );
        let mut ref_bn5 = src.clone();
        apply_with_offset(
            &mut ref_bn5,
            w as u32,
            h as u32,
            DitherAlgorithm::BlueNoise,
            5,
            offset,
        );
        let mut ref_global = src.clone();
        apply_with_offset(
            &mut ref_global,
            w as u32,
            h as u32,
            DitherAlgorithm::Bayer,
            4,
            offset,
        );

        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                let expected = match x {
                    0..16 => &ref_bayer2[i..i + 4],
                    16..32 => &ref_bn5[i..i + 4],
                    32..48 => &src[i..i + 4], // Off keeps untouched full 128 grays
                    _ => &ref_global[i..i + 4], // Untagged inherits global Bayer(4)
                };
                assert_eq!(
                    &mixed[i..i + 4],
                    expected,
                    "seam/mismatch at ({x},{y}) in mixed ordered + off + untagged frame"
                );
            }
        }
    }

    #[test]
    fn global_floyd_blocks_error_at_tagged_regions_and_dithers_ordered_regions() {
        // 3x2 grid mirroring floyd_redistributes_error_at_highlight_border_and_never_bleeds_from_highlight,
        // replacing the highlight cell at (1,0) with a tagged BlueNoise(2) cell (gray 100) and an Off cell.
        let (w, h) = (3u32, 2u32);
        let base = vec![
            80, 80, 80, 255, 100, 100, 100, 255, 0, 0, 0, 255, 80, 80, 80, 255, 0, 0, 0, 255, 0, 0,
            0, 255,
        ];
        // Tag (1,0) as Off first: Floyd must redistribute (0,0)'s error into (0,1) -> 255,
        // never leak into (1,0) (stays 100), and never bleed out of (1,0) into (2,0) (stays 0).
        let mut off_px = base.clone();
        let off_tags = vec![0, DitherTag::Off.encode(), 0, 0, 0, 0];
        apply_with_mask_tags_offset(
            &mut off_px,
            None,
            Some(&off_tags),
            w,
            h,
            Some((DitherAlgorithm::Floyd, 2)),
            (0, 0),
        );
        assert_eq!(&off_px[0..4], &[0, 0, 0, 255]);
        assert_eq!(
            &off_px[4..8],
            &[100, 100, 100, 255],
            "Off pixel keeps full gray"
        );
        assert_eq!(
            &off_px[8..12],
            &[0, 0, 0, 255],
            "no error leaked out of tagged cell"
        );
        assert_eq!(
            &off_px[12..16],
            &[255, 255, 255, 255],
            "Floyd error redistributed around tagged cell like highlight mask"
        );

        // Now tag (1,0) as Bayer(2): untagged Floyd pixels must be byte-identical to the Off case,
        // and (1,0) must equal standalone Bayer(2) applied to original gray 100 at (1,0).
        let mut bayer_px = base.clone();
        let bayer_tags = vec![0, DitherTag::Bayer(2).encode(), 0, 0, 0, 0];
        apply_with_mask_tags_offset(
            &mut bayer_px,
            None,
            Some(&bayer_tags),
            w,
            h,
            Some((DitherAlgorithm::Floyd, 2)),
            (0, 0),
        );
        let mut ref_bayer = base;
        apply(&mut ref_bayer, w, h, DitherAlgorithm::Bayer, 2);
        assert_eq!(&bayer_px[0..4], &off_px[0..4]);
        assert_eq!(&bayer_px[4..8], &ref_bayer[4..8]);
        assert_eq!(&bayer_px[8..12], &off_px[8..12]);
        assert_eq!(&bayer_px[12..16], &off_px[12..16]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_and_cpu_dither_for_match_byte_for_byte_and_keep_static_blue_noise_still() {
        use crate::color::HighlightColor;
        use crate::renderer::{
            render_frame_to_rgba, render_frame_to_rgba_cpu, with_test_device, Renderer,
        };
        use crate::shader::{PixelShader, RenderShader};

        with_test_device(|device, queue| {
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            // 1. Mixed Bayer(2), BlueNoise(4), Off, Untagged + highlight + stroke + image
            // tested under global None, Bayer(3), BlueNoise(5), Floyd(3) and nonzero offset.
            let mut png_bytes = Vec::new();
            {
                let mut img = ::image::RgbaImage::new(8, 8);
                for (x, y, p) in img.enumerate_pixels_mut() {
                    let alpha = if x < 4 { 0 } else { 255 };
                    let v = (40 + (x + y) * 14) as u8;
                    *p = ::image::Rgba([v, v, v, alpha]);
                }
                let mut cursor = std::io::Cursor::new(&mut png_bytes);
                img.write_to(&mut cursor, ::image::ImageFormat::Png)
                    .unwrap();
            }

            let globals: &[Option<(DitherAlgorithm, u8)>] = &[
                None,
                Some((DitherAlgorithm::Bayer, 3)),
                Some((DitherAlgorithm::BlueNoise, 5)),
                Some((DitherAlgorithm::Floyd, 3)),
            ];
            for &global in globals {
                for &offset in &[(0, 0), (9, -5)] {
                    let mut h = Context::new(64, 64);
                    h.set_gpu(device.clone(), queue.clone());
                    h.register_image_bytes("mem/half.png", &png_bytes).unwrap();
                    if let Some((algo, colors)) = global {
                        h.dither(algo, colors);
                    }
                    h.dither_offset(offset.0, offset.1);
                    h.background(50); // untagged background
                    h.no_stroke();

                    // Left strip (x 0..20): Bayer(2) vertical gradient
                    h.dither_for(DitherAlgorithm::Bayer, 2);
                    for y in 0..64 {
                        h.fill((y * 2).min(127) as u8);
                        h.rect(0.0, y as f32, 20.0, 1.0);
                    }
                    // Middle strip (x 20..40): BlueNoise(4) vertical gradient
                    h.dither_for(DitherAlgorithm::BlueNoise, 4);
                    for y in 0..64 {
                        h.fill((y * 2).min(127) as u8);
                        h.rect(20.0, y as f32, 20.0, 1.0);
                    }
                    // Right-top (x 40..64, y 0..32): Off (full 128 grays)
                    h.no_dither_for();
                    for y in 0..32 {
                        h.fill((y * 4).min(127) as u8);
                        h.rect(40.0, y as f32, 24.0, 1.0);
                    }
                    // Right-bottom (x 40..64, y 32..64): reset to Untagged (uses global)
                    h.dither_for_reset();
                    for y in 32..64 {
                        h.fill(((y - 32) * 4).min(127) as u8);
                        h.rect(40.0, y as f32, 24.0, 1.0);
                    }
                    // Highlight rect drawn while BlueNoise(2) is active -> spot color untouched!
                    h.dither_for(DitherAlgorithm::BlueNoise, 2);
                    h.highlight(HighlightColor::Magenta);
                    h.stroke(70);
                    h.stroke_weight(2.0);
                    h.rect(8.0, 8.0, 16.0, 16.0);
                    // Half-transparent image drawn with Bayer(3) over the BlueNoise strip:
                    // transparent left keeps BlueNoise(4), opaque right gets Bayer(3)!
                    h.dither_for(DitherAlgorithm::Bayer, 3);
                    h.image_size("mem/half.png", 22.0, 40.0, 16.0, 16.0);

                    let frame = h.take_frame_commands();
                    let gpu = render_frame_to_rgba(
                        device,
                        queue,
                        &mut renderer,
                        (64, 64),
                        &frame,
                        h.images(),
                        h.buffers(),
                        h.textures(),
                    )
                    .expect("GPU render failed");
                    let (cpu, _) = render_frame_to_rgba_cpu((64, 64), &frame, h.images());
                    assert_eq!(
                        gpu, cpu,
                        "GPU vs CPU mismatch for global={global:?} offset={offset:?}"
                    );

                    // Verify highlight interior stays exact Magenta
                    let hl_idx = (16 * 64 + 16) * 4;
                    assert_eq!(&gpu[hl_idx..hl_idx + 4], &[255, 0, 255, 255]);

                    // Verify Off region (x=52, y=15 -> fill(60) -> byte 120) keeps full gray
                    let off_idx = (15 * 64 + 52) * 4;
                    let expected_60 = ((60.0_f32 / 127.0) * 255.0 + 0.5).floor() as u8;
                    assert_eq!(
                        gpu[off_idx], expected_60,
                        "Off region altered under global={global:?}"
                    );

                    // Verify Bayer(2) region (x=4, y=32) only outputs 0 or 255
                    let b2_idx = (32 * 64 + 4) * 4;
                    assert!(
                        gpu[b2_idx] == 0 || gpu[b2_idx] == 255,
                        "Bayer(2) pixel should be binary, got {}",
                        gpu[b2_idx]
                    );
                }
            }

            // 2. Static BlueNoise region next to a moving Bayer shape stays byte-identical on GPU!
            let render_moving = |renderer: &mut Renderer, circle_y: f32| -> Vec<u8> {
                let mut h = Context::new(64, 64);
                h.set_gpu(device.clone(), queue.clone());
                h.no_stroke();
                // Left half: static BlueNoise(3) gradient
                h.dither_for(DitherAlgorithm::BlueNoise, 3);
                for y in 0..64 {
                    h.fill((y * 2).min(127) as u8);
                    h.rect(0.0, y as f32, 32.0, 1.0);
                }
                // Right half: moving Bayer(2) circle over static Bayer(4) background
                h.dither_for(DitherAlgorithm::Bayer, 4);
                h.fill(64);
                h.rect(32.0, 0.0, 32.0, 64.0);
                h.dither_for(DitherAlgorithm::Bayer, 2);
                h.fill(90);
                h.circle(48.0, circle_y, 20.0);

                let frame = h.take_frame_commands();
                let gpu = render_frame_to_rgba(
                    device,
                    queue,
                    renderer,
                    (64, 64),
                    &frame,
                    h.images(),
                    h.buffers(),
                    h.textures(),
                )
                .expect("GPU render failed");
                let (cpu, _) = render_frame_to_rgba_cpu((64, 64), &frame, h.images());
                assert_eq!(gpu, cpu);
                gpu
            };
            let f_a = render_moving(&mut renderer, 18.0);
            let f_b = render_moving(&mut renderer, 46.0);
            // Every pixel in the static BlueNoise left half (x in 0..32) must be byte-identical!
            for y in 0..64usize {
                let row_start = y * 64 * 4;
                let half_end = row_start + 32 * 4;
                assert_eq!(
                    &f_a[row_start..half_end],
                    &f_b[row_start..half_end],
                    "static BlueNoise left half changed at row {y} when Bayer circle moved"
                );
            }
            assert_ne!(f_a, f_b, "moving Bayer circle should change right half");

            // 3. RenderShader & PixelShader tagging + post-effect tag preservation on GPU.
            let rs = RenderShader::new(
                r#"
struct Varyings { u: f32 }
fn vertex(i: u32, inst: u32) -> Vertex {
    var pos = array<vec2f, 6>(
        vec2f(0.0, 0.0), vec2f(32.0, 0.0), vec2f(32.0, 32.0),
        vec2f(0.0, 0.0), vec2f(32.0, 32.0), vec2f(0.0, 32.0),
    );
    return Vertex(pos[i], Varyings(pos[i].x / 32.0));
}
fn fragment(v: Varyings) -> vec4f {
    // Left half opaque mid-gray, right half transparent (must preserve underlying tag!)
    if (v.u >= 0.5) {
        return vec4f(0.5, 0.5, 0.5, 0.0);
    }
    return vec4f(0.5, 0.5, 0.5, 1.0);
}
"#,
            );
            let ps_identity = PixelShader::new(
                r#"
fn shade(uv: vec2f, color: vec4f) -> vec4f {
    return color;
}
"#,
            );
            let mut h = Context::new(32, 32);
            h.set_gpu(device.clone(), queue.clone());
            h.dither(DitherAlgorithm::Bayer, 2); // global Bayer(2)
            h.no_stroke();
            // Fill whole canvas with Off (mid-gray 64 -> byte 128)
            h.no_dither_for();
            h.fill(64);
            h.rect(0.0, 0.0, 32.0, 32.0);
            // Draw RenderShader with Bayer(2): opaque left half (x 0..16) gets Bayer(2),
            // transparent right half (x 16..32) keeps Off tag (full gray 128)!
            h.dither_for(DitherAlgorithm::Bayer, 2);
            h.draw_triangles(&rs, 6);
            // Reset to untagged and run identity PixelShader post-effect: must preserve tags!
            h.dither_for_reset();
            h.draw_shader(&ps_identity);

            let frame = h.take_frame_commands();
            let gpu = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (32, 32),
                &frame,
                h.images(),
                h.buffers(),
                h.textures(),
            )
            .expect("GPU shader render failed");
            let expected_mid = ((64.0_f32 / 127.0) * 255.0 + 0.5).floor() as u8;
            // Left half (RenderShader opaque, tagged Bayer(2)) must be binary 0 or 255
            for y in 0..32usize {
                for x in 0..16usize {
                    let v = gpu[(y * 32 + x) * 4];
                    assert!(
                        v == 0 || v == 255,
                        "RenderShader Bayer(2) pixel ({x},{y}) should be binary, got {v}"
                    );
                }
                // Right half (RenderShader transparent -> kept Off tag through untagged PixelShader)
                for x in 16..32usize {
                    let v = gpu[(y * 32 + x) * 4];
                    assert_eq!(
                        v, expected_mid,
                        "transparent RenderShader + untagged PixelShader altered Off pixel ({x},{y})"
                    );
                }
            }

            // 4. PixelShader with explicit dither_for tags the whole canvas.
            let mut h2 = Context::new(32, 32);
            h2.set_gpu(device.clone(), queue.clone());
            h2.background(64);
            h2.dither_for(DitherAlgorithm::Bayer, 2);
            h2.draw_shader(&ps_identity);
            let frame2 = h2.take_frame_commands();
            let gpu2 = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (32, 32),
                &frame2,
                h2.images(),
                h2.buffers(),
                h2.textures(),
            )
            .expect("GPU tagged pixel shader failed");
            assert!(
                gpu2.as_chunks::<4>()
                    .0
                    .iter()
                    .all(|px| px[0] == 0 || px[0] == 255),
                "tagged PixelShader with Bayer(2) should quantize all canvas pixels to 0/255"
            );
        });
    }
}
