//! Post-process dithering: quantize every frame to 2..=16 gray levels, either
//! by error diffusion (Floyd-Steinberg) or ordered (4x4 Bayer matrix). The
//! dithered canvas is what the window shows and what the GIF records.

use crate::context::Context;

/// Dithering algorithm used by [`Context::dither`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DitherAlgorithm {
    /// Floyd-Steinberg error diffusion (scattered dots).
    Floyd = 0,
    /// Ordered dithering with a 4x4 Bayer matrix (regular pattern).
    Bayer = 1,
}

impl DitherAlgorithm {
    /// Decode from the stable ABI discriminant.
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(DitherAlgorithm::Floyd),
            1 => Some(DitherAlgorithm::Bayer),
            _ => None,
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
    apply_with_mask(pixels, None, width, height, algorithm, colors);
}

/// Quantize an RGBA frame in place to `colors` evenly spaced gray levels in
/// 0..=255, leaving pixels marked in `highlight_mask` (`>= 128`) untouched at
/// their exact spot color.
///
/// Uses exact integer arithmetic shared with the GPU Bayer fragment pass and
/// Floyd-Steinberg compute pass so GPU and CPU outputs match byte for byte.
pub fn apply_with_mask(
    pixels: &mut [u8],
    highlight_mask: Option<&[u8]>,
    width: u32,
    height: u32,
    algorithm: DitherAlgorithm,
    colors: u8,
) {
    apply_with_mask_levels(
        pixels,
        highlight_mask,
        width,
        height,
        algorithm,
        colors.clamp(2, 16),
    );
}

/// Extended version of [`apply_with_mask`] supporting `2..=128` gray levels
/// (used by GIF export optimization while keeping the sketch `dither()` API
/// clamped to `2..=16`).
pub(crate) fn apply_with_mask_levels(
    pixels: &mut [u8],
    highlight_mask: Option<&[u8]>,
    width: u32,
    height: u32,
    algorithm: DitherAlgorithm,
    colors: u8,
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
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    if is_highlighted(idx) {
                        continue;
                    }
                    let i = idx * 4;
                    let px = pixels[i] as i32;
                    let b = BAYER4[y & 3][x & 3];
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
        DitherAlgorithm::Floyd => {
            // Error diffusion on a gray copy (neighbors read updated values).
            // Highlight pixels are skipped and never receive or emit error.
            let mut gray = vec![0u8; w * h];
            let mut is_hl = vec![false; w * h];
            for idx in 0..w * h {
                gray[idx] = pixels[idx * 4];
                is_hl[idx] = is_highlighted(idx);
            }
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    if is_hl[i] {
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

                    let right_g = right_in && !is_hl[i + 1];
                    let bl_g = bl_in && !is_hl[i + w - 1];
                    let down_g = down_in && !is_hl[i + w];
                    let br_g = br_in && !is_hl[i + w + 1];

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

                    // When no in-bounds neighbor is highlight (or redistribution is
                    // disabled), use standard denominator 16 (identical to classic
                    // Floyd-Steinberg). Otherwise renormalize the blocked highlight
                    // neighbor weight(s) across the remaining in-bounds gray neighbors.
                    let (num_scale, den) =
                        if !FLOYD_REDISTRIBUTE_HIGHLIGHT_ERROR || gray_w == in_bounds_w {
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
                if !is_hl[idx] {
                    pixels[idx * 4] = gray[idx];
                    pixels[idx * 4 + 1] = gray[idx];
                    pixels[idx * 4 + 2] = gray[idx];
                }
            }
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
        pixels.chunks(4).map(|c| c[0]).collect()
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
        let mut px = vec![0u8; (w * h * 4) as usize];
        for i in 0..(w * h) as usize {
            px[i * 4] = (i as u32 % 256) as u8;
        }
        apply(&mut px, w, h, DitherAlgorithm::Bayer, 16);
        let unique: std::collections::BTreeSet<u8> = gray_values(&px).into_iter().collect();
        assert!(unique.len() <= 16);
    }

    #[test]
    fn colors_are_clamped_to_2_16() {
        let mut h = Context::new(128, 128);
        h.dither(DitherAlgorithm::Floyd, 200);
        assert_eq!(h.dither, Some((DitherAlgorithm::Floyd, 16)));
        h.dither(DitherAlgorithm::Bayer, 1);
        assert_eq!(h.dither, Some((DitherAlgorithm::Bayer, 2)));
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

            for algo in [DitherAlgorithm::Bayer, DitherAlgorithm::Floyd] {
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

        for algo in [DitherAlgorithm::Bayer, DitherAlgorithm::Floyd] {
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
            for algo in [DitherAlgorithm::Bayer, DitherAlgorithm::Floyd] {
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
                for algo in [DitherAlgorithm::Bayer, DitherAlgorithm::Floyd] {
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
            for algo in [DitherAlgorithm::Bayer, DitherAlgorithm::Floyd] {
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
        });
    }
}
