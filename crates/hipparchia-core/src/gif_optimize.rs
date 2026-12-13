//! Pure-Rust animated GIF optimizer built on top of the `gif` crate.
//!
//! Shared by both the desktop editor (`hipparchia-editor`) and the web editor
//! (`hipparchia-wasm` -> `web/editor`) so every optimization option behaves
//! identically on both platforms.
//!
//! Default [`GifOptimizeOptions::default_for_fps`] delegates to the exact same
//! `gif::Frame::from_rgba` path as [`crate::MemoryGifEncoder`], reproducing
//! today's output byte-for-byte when the user leaves all settings at defaults.

use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::dither::{apply_with_mask_levels, quantization_palette_levels, DitherAlgorithm};

/// The six exact Hipparchia spot highlight RGB triplets (the six non-gray RGB cube corners).
const HIGHLIGHT_SPOT_RGBS: [[u8; 3]; 6] = [
    [255, 0, 0],   // Red
    [0, 255, 0],   // Green
    [0, 0, 255],   // Blue
    [255, 255, 0], // Yellow
    [255, 0, 255], // Magenta
    [0, 255, 255], // Cyan
];

/// Raw recorded RGBA8 animation frames captured once from a sketch run.
/// Kept in the export preview modal so re-encoding with new optimization
/// settings never needs to re-run the sketch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordedGifFrames {
    pub width: u32,
    pub height: u32,
    pub fps: u16,
    /// Tightly packed RGBA8 frames (`width * height * 4` bytes each).
    pub frames: Vec<Vec<u8>>,
}

impl RecordedGifFrames {
    /// Create an empty recording buffer for `width` x `height` frames at `fps`.
    pub fn new(width: u32, height: u32, fps: u16) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("GIF dimensions must be non-zero".to_string());
        }
        Ok(Self {
            width,
            height,
            fps: fps.max(1),
            frames: Vec::new(),
        })
    }

    /// Append one tightly packed RGBA8 frame (`width * height * 4` bytes).
    pub fn push_frame(&mut self, rgba: Vec<u8>) -> Result<(), String> {
        let expected = (self.width as usize)
            .saturating_mul(self.height as usize)
            .saturating_mul(4);
        if rgba.len() != expected {
            return Err(format!(
                "invalid RGBA buffer length: got {}, expected {expected}",
                rgba.len()
            ));
        }
        self.frames.push(rgba);
        Ok(())
    }

    /// Number of recorded source frames.
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }
}

/// Dithering mode for GIF export optimization.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GifDither {
    #[default]
    None = 0,
    Floyd = 1,
    Bayer = 2,
    BlueNoise = 3,
}

impl GifDither {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::Floyd),
            2 => Some(Self::Bayer),
            3 => Some(Self::BlueNoise),
            _ => None,
        }
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "Off",
            Self::Floyd => "Floyd",
            Self::Bayer => "Bayer",
            Self::BlueNoise => "BlueNoise",
        }
    }
}

/// Loop mode for exported GIFs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GifLoop {
    #[default]
    Forever,
    /// Total number of playthroughs (`>= 1`; `1` = play once with no repeat).
    Times(u16),
}

impl GifLoop {
    /// Encode as a signed integer for FFI/Wasm (`0` = forever, `n >= 1` = play N times).
    pub fn to_i32(self) -> i32 {
        match self {
            Self::Forever => 0,
            Self::Times(n) => i32::from(n.max(1)),
        }
    }

    /// Decode from FFI/Wasm (`<= 0` = forever, `n >= 1` = play N times).
    pub fn from_i32(v: i32) -> Self {
        if v <= 0 {
            Self::Forever
        } else {
            Self::Times(v.min(i32::from(u16::MAX)) as u16)
        }
    }

    fn to_gif_repeat(self) -> gif::Repeat {
        match self {
            Self::Forever => gif::Repeat::Infinite,
            // GIF89a NETSCAPE2.0 loop count is the number of *additional* repeats
            // after the initial play; Finite(0) omits the extension (plays once).
            Self::Times(n) => gif::Repeat::Finite(n.saturating_sub(1)),
        }
    }
}

/// GIF delay in 10 ms units (centiseconds) matching [`crate::MemoryGifEncoder`].
pub fn default_delay_cs(fps: u16) -> u16 {
    let f = fps.max(1) as u32;
    ((100 + f / 2) / f).max(1) as u16
}

/// All user-configurable GIF optimization parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GifOptimizeOptions {
    /// Per-frame delay in centiseconds (10 ms units, `>= 1`).
    pub delay_cs: u16,
    /// Keep every Nth frame (`1`, `2`, `3`, or `4`).
    pub frame_skip: u8,
    /// Number of gray levels (`2..=128`). Spot highlight color stays intact.
    pub colors: u8,
    /// Dithering algorithm applied when reducing gray levels.
    pub dither: GifDither,
    /// Whole-number nearest-neighbor scale multiplier (`1`, `2`, `3`, or `4`).
    pub scale: u8,
    /// Lossy compression level (`0` = off, `1..=200`).
    pub lossy: u8,
    /// Lossless inter-frame bounding-box + transparency differencing.
    pub frame_diff: bool,
    /// Loop count: forever or N plays.
    pub loop_count: GifLoop,
}

impl GifOptimizeOptions {
    /// Defaults that reproduce [`crate::MemoryGifEncoder`] byte-for-byte.
    pub fn default_for_fps(fps: u16) -> Self {
        Self {
            delay_cs: default_delay_cs(fps),
            frame_skip: 1,
            colors: 128,
            dither: GifDither::None,
            scale: 1,
            lossy: 0,
            frame_diff: false,
            loop_count: GifLoop::Forever,
        }
    }

    /// Clamp all fields to valid supported ranges.
    pub fn normalized(self) -> Self {
        Self {
            delay_cs: self.delay_cs.max(1),
            frame_skip: self.frame_skip.clamp(1, 4),
            colors: self.colors.clamp(2, 128),
            dither: self.dither,
            scale: self.scale.clamp(1, 4),
            lossy: self.lossy.min(200),
            frame_diff: self.frame_diff,
            loop_count: match self.loop_count {
                GifLoop::Forever => GifLoop::Forever,
                GifLoop::Times(n) => GifLoop::Times(n.max(1)),
            },
        }
    }

    /// Delay in milliseconds (`delay_cs * 10`).
    pub fn delay_ms(&self) -> u32 {
        u32::from(self.delay_cs.max(1)) * 10
    }

    /// True when the options match the exact legacy RGBA quantization path.
    pub fn uses_legacy_rgba_encoder(&self) -> bool {
        let n = self.normalized();
        n.colors == 128 && n.dither == GifDither::None && n.lossy == 0 && !n.frame_diff
    }

    /// True when all fields equal [`Self::default_for_fps`].
    pub fn is_default_for_fps(&self, fps: u16) -> bool {
        self.normalized() == Self::default_for_fps(fps)
    }

    /// Output pixel dimensions after integer scaling.
    pub fn output_dimensions(&self, src_width: u32, src_height: u32) -> (u32, u32) {
        let s = u32::from(self.scale.clamp(1, 4));
        (src_width.saturating_mul(s), src_height.saturating_mul(s))
    }

    /// Output frame count after frame skipping.
    pub fn output_frame_count(&self, src_frames: usize) -> usize {
        if src_frames == 0 {
            return 0;
        }
        let step = usize::from(self.frame_skip.clamp(1, 4));
        src_frames.div_ceil(step)
    }
}

/// Output from [`fit_gif_to_target_size`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetSizeResult {
    pub options: GifOptimizeOptions,
    pub bytes: Vec<u8>,
    pub file_size: usize,
    pub target_bytes: usize,
    pub fits: bool,
    pub summary: String,
}

/// Scale `delay_cs` proportionally when changing `frame_skip` from `old_skip`
/// to `new_skip` so real-time playback speed stays consistent.
pub fn scale_delay_for_frame_skip(delay_cs: u16, old_skip: u8, new_skip: u8) -> u16 {
    let old_s = u32::from(old_skip.clamp(1, 4));
    let new_s = u32::from(new_skip.clamp(1, 4));
    let num = u32::from(delay_cs.max(1))
        .saturating_mul(new_s)
        .saturating_add(old_s / 2);
    (num / old_s).clamp(1, u32::from(u16::MAX)) as u16
}

fn is_pure_highlight_rgb(rgb: [u8; 3]) -> bool {
    HIGHLIGHT_SPOT_RGBS.contains(&rgb)
}

fn is_achromatic(rgb: [u8; 3]) -> bool {
    rgb[0] == rgb[1] && rgb[1] == rgb[2]
}

fn scale_rgba_nearest(rgba: &[u8], width: u32, height: u32, scale: u8) -> Vec<u8> {
    let s = usize::from(scale.clamp(1, 4));
    if s == 1 {
        return rgba.to_vec();
    }
    let w = width as usize;
    let h = height as usize;
    let out_w = w * s;
    let out_h = h * s;
    let mut out = vec![0u8; out_w * out_h * 4];
    for y in 0..h {
        for x in 0..w {
            let src = (y * w + x) * 4;
            let px = &rgba[src..src + 4];
            for sy in 0..s {
                let dst_row = (y * s + sy) * out_w;
                for sx in 0..s {
                    let dst = (dst_row + x * s + sx) * 4;
                    out[dst..dst + 4].copy_from_slice(px);
                }
            }
        }
    }
    out
}

fn scale_indexed_nearest(indices: &[u8], width: u32, height: u32, scale: u8) -> Vec<u8> {
    let s = usize::from(scale.clamp(1, 4));
    if s == 1 {
        return indices.to_vec();
    }
    let w = width as usize;
    let h = height as usize;
    let out_w = w * s;
    let out_h = h * s;
    let mut out = vec![0u8; out_w * out_h];
    for y in 0..h {
        let src_row = y * w;
        for sy in 0..s {
            let dst_row = (y * s + sy) * out_w;
            for x in 0..w {
                let v = indices[src_row + x];
                let dst = dst_row + x * s;
                out[dst..dst + s].fill(v);
            }
        }
    }
    out
}

/// Quantize achromatic pixels to `colors` evenly spaced gray levels without
/// dithering, leaving masked highlight/chromatic pixels untouched.
fn quantize_gray_nearest(pixels: &mut [u8], highlight_mask: &[u8], colors: u8) {
    let colors = colors.clamp(2, 128);
    let n = i32::from(colors - 1);
    let palette = quantization_palette_levels(colors);
    let (chunks, _) = pixels.as_chunks_mut::<4>();
    for (idx, chunk) in chunks.iter_mut().enumerate() {
        if highlight_mask.get(idx).copied().unwrap_or(0) >= 128 {
            continue;
        }
        let px = i32::from(chunk[0]);
        let k = ((px * n + 127) / 255).clamp(0, n) as usize;
        let q = palette[k];
        chunk[0] = q;
        chunk[1] = q;
        chunk[2] = q;
    }
}

struct GlobalPalette {
    /// Flat RGB bytes for `gif::Encoder::new(..., &palette_rgb)`.
    palette_rgb: Vec<u8>,
    /// RGB triplet per palette index.
    entries: Vec<[u8; 3]>,
    /// True when the palette index represents a non-gray (highlight/chromatic) color.
    is_chromatic: Vec<bool>,
    /// Rank of each palette index among the sorted used gray levels (`None` for
    /// chromatic or transparent indices).
    gray_rank: Vec<Option<u8>>,
    /// Number of distinct opaque gray levels present in the palette.
    gray_count: usize,
    /// Representative adjacent gray step (`<= 64`) for tonal LZW matching,
    /// or `0.0` when all adjacent gray gaps exceed 64 (e.g. 2–4 level art).
    tonal_step: f32,
    /// Largest pairwise gray difference `<= MAX_TONAL_PX_ERR` present in the
    /// palette (`0` when no pair of used grays is within `MAX_TONAL_PX_ERR`).
    max_tonal_span: u8,
    /// Minimum adjacent gap between sorted used gray levels (`0` if `< 2` grays).
    min_gray_gap: u8,
    /// Direct lookup from gray byte `0..=255` -> nearest gray palette index.
    gray_lut: [u8; 256],
    /// Exact map from RGB triplet -> palette index for all palette entries.
    exact_map: BTreeMap<[u8; 3], u8>,
    /// Reserved transparent color index when `frame_diff` is enabled.
    transparent_idx: Option<u8>,
}

impl GlobalPalette {
    fn build(frames: &[Vec<u8>], reserve_transparent: bool) -> Self {
        let mut pure_highlights = Vec::<[u8; 3]>::new();
        let mut gray_used = [false; 256];
        let mut other_chromatic: BTreeMap<[u8; 3], usize> = BTreeMap::new();

        for frame in frames {
            for px in frame.as_chunks::<4>().0 {
                let rgb = [px[0], px[1], px[2]];
                if is_achromatic(rgb) {
                    gray_used[usize::from(rgb[0])] = true;
                } else if is_pure_highlight_rgb(rgb) {
                    if !pure_highlights.contains(&rgb) {
                        pure_highlights.push(rgb);
                    }
                } else {
                    *other_chromatic.entry(rgb).or_insert(0) += 1;
                }
            }
        }
        pure_highlights.sort_unstable();

        let max_opaque = if reserve_transparent { 255 } else { 256 };
        let mut entries: Vec<[u8; 3]> = Vec::with_capacity(max_opaque + 1);

        // 1. Always include pure spot highlight colors first so they are never lost.
        for rgb in pure_highlights {
            if entries.len() < max_opaque {
                entries.push(rgb);
            }
        }

        // 2. Include all used achromatic gray levels (at most 128 in Hipparchia).
        for (g, &used) in gray_used.iter().enumerate() {
            if used && entries.len() < max_opaque {
                let v = g as u8;
                entries.push([v, v, v]);
            }
        }

        // 3. Include any remaining chromatic colors (e.g. from custom shaders) by frequency.
        if !other_chromatic.is_empty() && entries.len() < max_opaque {
            let mut ranked: Vec<([u8; 3], usize)> = other_chromatic.into_iter().collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (rgb, _) in ranked {
                if entries.len() >= max_opaque {
                    break;
                }
                entries.push(rgb);
            }
        }

        // Guarantee at least one opaque entry so LUTs and GIF color tables are valid.
        if entries.is_empty() {
            entries.push([0, 0, 0]);
        }

        let opaque_count = entries.len();
        let transparent_idx = if reserve_transparent {
            let idx = entries.len() as u8;
            entries.push([0, 0, 0]);
            Some(idx)
        } else {
            None
        };

        let mut is_chromatic = vec![false; entries.len()];
        let mut gray_rank = vec![None; entries.len()];
        let mut exact_map = BTreeMap::new();
        let mut gray_entries: Vec<(u8, u8)> = Vec::new();
        for (idx, &rgb) in entries.iter().take(opaque_count).enumerate() {
            let i = idx as u8;
            exact_map.insert(rgb, i);
            if is_achromatic(rgb) {
                gray_entries.push((rgb[0], i));
            } else {
                is_chromatic[idx] = true;
            }
        }
        gray_entries.sort_unstable_by_key(|&(val, _)| val);
        for (rank, &(_, idx)) in gray_entries.iter().enumerate() {
            gray_rank[usize::from(idx)] = Some(rank as u8);
        }

        let gray_count = gray_entries.len();
        let mut all_gaps: Vec<u8> = gray_entries
            .windows(2)
            .map(|w| w[1].0.saturating_sub(w[0].0))
            .filter(|&g| g > 0)
            .collect();
        all_gaps.sort_unstable();
        let min_gray_gap = all_gaps.first().copied().unwrap_or(0);
        let small_gaps: Vec<u8> = all_gaps.iter().copied().filter(|&g| g <= 64).collect();
        let tonal_step = if small_gaps.is_empty() {
            0.0
        } else {
            f32::from(small_gaps[small_gaps.len() / 2])
        };
        let max_tonal_cap = MAX_TONAL_PX_ERR as u8;
        let mut max_tonal_span = 0u8;
        for (i, &(ga, _)) in gray_entries.iter().enumerate() {
            for &(gb, _) in &gray_entries[i + 1..] {
                let d = gb.saturating_sub(ga);
                if d <= max_tonal_cap && d > max_tonal_span {
                    max_tonal_span = d;
                }
            }
        }

        let mut gray_lut = [0u8; 256];
        for g in 0..=255u8 {
            if let Some(&(_, best_idx)) = gray_entries
                .iter()
                .min_by_key(|&&(val, _)| i32::from(val).abs_diff(i32::from(g)))
            {
                gray_lut[usize::from(g)] = best_idx;
            } else {
                gray_lut[usize::from(g)] = 0;
            }
        }

        let mut palette_rgb = Vec::with_capacity(entries.len() * 3);
        for rgb in &entries {
            palette_rgb.extend_from_slice(rgb);
        }

        Self {
            palette_rgb,
            entries,
            is_chromatic,
            gray_rank,
            gray_count,
            tonal_step,
            max_tonal_span,
            min_gray_gap,
            gray_lut,
            exact_map,
            transparent_idx,
        }
    }

    fn map_rgb(&self, rgb: [u8; 3]) -> u8 {
        if is_achromatic(rgb) {
            return self.gray_lut[usize::from(rgb[0])];
        }
        if let Some(&idx) = self.exact_map.get(&rgb) {
            return idx;
        }
        // Fallback for overflow custom-shader chromatic pixels: nearest opaque entry.
        let opaque_len = self
            .transparent_idx
            .map(usize::from)
            .unwrap_or(self.entries.len());
        let mut best_idx = 0u8;
        let mut best_dist = u32::MAX;
        for (i, &c) in self.entries.iter().take(opaque_len).enumerate() {
            let dr = i32::from(rgb[0]) - i32::from(c[0]);
            let dg = i32::from(rgb[1]) - i32::from(c[1]);
            let db = i32::from(rgb[2]) - i32::from(c[2]);
            let d = (dr * dr + dg * dg + db * db) as u32;
            if d < best_dist {
                best_dist = d;
                best_idx = i as u8;
            }
        }
        best_idx
    }

    fn gray_value(&self, idx: u8) -> u8 {
        self.entries[usize::from(idx)][0]
    }

    /// True if `a` and `b` are adjacent gray levels in the sorted palette (1 palette step apart).
    fn is_adjacent_gray(&self, a: u8, b: u8) -> bool {
        match (
            self.gray_rank.get(usize::from(a)).copied().flatten(),
            self.gray_rank.get(usize::from(b)).copied().flatten(),
        ) {
            (Some(ra), Some(rb)) => ra.abs_diff(rb) == 1,
            _ => false,
        }
    }
}

/// Hard per-pixel gray error ceiling for tonal LZW substitutions (out of 255).
/// Keeps visual distortion bounded even at `lossy = 200`.
const MAX_TONAL_PX_ERR: f32 = 74.0;

/// Palette-step-aware parameters derived from `(GlobalPalette, lossy)`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct LossyParams {
    /// Hard maximum per-pixel gray error (against `desired_g`) for tonal LZW matching.
    max_tonal_err: f32,
    /// Per-pixel tonal error budget refill rate (in gray units per pixel).
    tonal_rate: f32,
    /// Cap on accumulated tonal error budget.
    tonal_max_budget: f32,
    /// Horizontal-run fallback tolerance (in gray units).
    run_tol: f32,
    /// Temporal hysteresis tolerance for changed source pixels (in gray units).
    temporal_tol: f32,
    /// Maximum 1-step gray gap eligible for LZW-guided isolated-pixel despeckling.
    despeckle_max_gap: u8,
    /// Whether 3-of-4 neighbor speckles are allowed (otherwise strict 4-of-4).
    despeckle_allow_3of4: bool,
    /// Despeckle token refill rate (flips allowed per pixel).
    despeckle_rate: f32,
}

impl LossyParams {
    fn new(palette: &GlobalPalette, lossy: u8) -> Self {
        if lossy == 0 || palette.gray_count < 2 {
            return Self {
                max_tonal_err: 0.0,
                tonal_rate: 0.0,
                tonal_max_budget: 0.0,
                run_tol: 0.0,
                temporal_tol: 0.0,
                despeckle_max_gap: 0,
                despeckle_allow_3of4: false,
                despeckle_rate: 0.0,
            };
        }

        let l = f32::from(lossy);
        let t = l / 200.0;

        let (max_tonal_err, tonal_rate, tonal_max_budget, run_tol, temporal_tol) =
            if palette.tonal_step > 0.0 && palette.max_tonal_span > 0 {
                let step = palette.tonal_step;
                let span_cap = f32::from(palette.max_tonal_span).min(MAX_TONAL_PX_ERR);
                let abs_tol = l * 0.34;
                // From lossy = 1, allow 1 full palette step (throttled by `tonal_rate`),
                // climbing past 2 steps as the slider rises, bounded by `span_cap` (<= 74).
                let step_tol = step * (1.0 + 1.5 * t);
                let max_err = abs_tol.max(step_tol).min(span_cap);
                // Smoothly ramp the per-pixel error budget from ~10% of 1 palette step at
                // lossy=1 up to 1 full step/px around lossy=40, then scale with max_err.
                let step_frac = 0.08 + 0.84 * (l / 40.0).min(1.0) + 0.6 * t;
                let rate = (step * step_frac).max(abs_tol * 0.65).min(span_cap);
                let max_budget = max_err * 2.0;
                let run_tol = max_err;
                let temporal_tol = abs_tol
                    .max(step * (l / 25.0).min(1.0 + 1.5 * t))
                    .min(max_err);
                (max_err, rate, max_budget, run_tol, temporal_tol)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0)
            };

        // Bounded LZW-guided isolated-pixel despeckling for wide-gap (2–4 level) palettes
        // where adjacent grays are > 64 apart. Error limit and flip budget grow with `lossy`.
        let (despeckle_max_gap, despeckle_allow_3of4, despeckle_rate) = if palette.min_gray_gap > 64
        {
            if palette.min_gray_gap <= 96 {
                // 4-level palettes (e.g. {0, 85, 170, 255}, gap 85): active from low lossy.
                let rate = 0.015 + 0.38 * t;
                (96, lossy >= 50, rate)
            } else if palette.min_gray_gap <= 140 {
                // 3-level palettes (e.g. {0, 128, 255}, gap 127..128): active from lossy >= 15.
                if lossy >= 15 {
                    let u = f32::from(lossy - 15) / 185.0;
                    (140, lossy >= 75, 0.015 + 0.35 * u)
                } else {
                    (0, false, 0.0)
                }
            } else {
                // 2-level palettes (e.g. {0, 255}, gap 241..255): higher slider positions only,
                // conservative flip budget so structure stays recognizable.
                if lossy >= 50 {
                    let u = f32::from(lossy - 50) / 150.0;
                    (255, lossy >= 120, 0.01 + 0.22 * u)
                } else {
                    (0, false, 0.0)
                }
            }
        } else {
            (0, false, 0.0)
        };

        Self {
            max_tonal_err,
            tonal_rate,
            tonal_max_budget,
            run_tol,
            temporal_tol,
            despeckle_max_gap,
            despeckle_allow_3of4,
            despeckle_rate,
        }
    }

    fn is_noop(&self) -> bool {
        self.max_tonal_err <= 0.0 && self.despeckle_max_gap == 0
    }
}

/// Nested slider checkpoints evaluated alongside the requested `lossy` value
/// so a higher slider setting never emits a larger LZW stream than a gentler
/// setting within the same error budget.
const LOSSY_CHECKPOINTS: &[u8] = &[1, 5, 10, 25, 50, 100, 150];

/// Build the deduplicated list of active `LossyParams` up to `lossy`.
fn build_lossy_ladder(palette: &GlobalPalette, lossy: u8) -> Vec<LossyParams> {
    if lossy == 0 || palette.gray_count < 2 {
        return Vec::new();
    }
    let mut ladder: Vec<LossyParams> = Vec::with_capacity(LOSSY_CHECKPOINTS.len() + 1);
    for &cp in LOSSY_CHECKPOINTS {
        if cp < lossy {
            let p = LossyParams::new(palette, cp);
            if !p.is_noop() && ladder.last() != Some(&p) {
                ladder.push(p);
            }
        }
    }
    let p_target = LossyParams::new(palette, lossy);
    if !p_target.is_noop() && ladder.last() != Some(&p_target) {
        ladder.push(p_target);
    }
    ladder
}

/// Minimum LZW code size used by the GIF encoder for a palette of `len` entries.
fn gif_min_code_size(palette_entries: usize) -> u8 {
    let mut bits = 2u8;
    while (1usize << bits) < palette_entries && bits < 8 {
        bits += 1;
    }
    bits
}

/// Compact shadow LZW trie mirroring GIF89a's 12-bit LZW encoder (`weezl`).
///
/// Used by our pure-Rust lossy GIF compressor (the same principle as
/// `gifsicle --lossy` / ezgif's lossy slider): whenever an already-existing
/// dictionary continuation matches the target gray pixel within `tol`, we emit
/// it to extend the current LZW code at zero code cost instead of breaking the
/// match. Highlight/chromatic pixels are never altered.
struct ShadowLzw {
    first_free: u16,
    next_code: u16,
    first_child: [u16; 4096],
    next_sibling: [u16; 4096],
    edge_sym: [u8; 4096],
}

impl ShadowLzw {
    const NONE: u16 = u16::MAX;

    fn new(min_code_size: u8) -> Self {
        let clear_code = 1u16 << min_code_size.clamp(2, 8);
        let first_free = clear_code + 2;
        Self {
            first_free,
            next_code: first_free,
            first_child: [Self::NONE; 4096],
            next_sibling: [Self::NONE; 4096],
            edge_sym: [0; 4096],
        }
    }

    fn reset(&mut self) {
        self.first_child[..usize::from(self.next_code)].fill(Self::NONE);
        self.next_code = self.first_free;
    }

    fn find_exact(&self, prefix: u16, sym: u8) -> Option<u16> {
        let mut child = self.first_child[usize::from(prefix)];
        while child != Self::NONE {
            if self.edge_sym[usize::from(child)] == sym {
                return Some(child);
            }
            child = self.next_sibling[usize::from(child)];
        }
        None
    }

    fn insert(&mut self, prefix: u16, sym: u8) {
        if self.next_code < 4096 {
            let code = self.next_code;
            self.next_code += 1;
            self.edge_sym[usize::from(code)] = sym;
            self.next_sibling[usize::from(code)] = self.first_child[usize::from(prefix)];
            self.first_child[usize::from(prefix)] = code;
        } else {
            self.reset();
        }
    }
}

/// Estimate the GIF LZW bit length for an indexed pixel buffer.
fn estimate_lzw_bits(buf: &[u8], min_code_size: u8) -> usize {
    if buf.is_empty() {
        return 0;
    }
    let mcs = min_code_size.clamp(2, 8);
    let mut lzw = ShadowLzw::new(mcs);
    let mut code_bits = usize::from(mcs) + 1;
    let mut bits = code_bits; // initial clear code
    let mut prefix = u16::from(buf[0]);
    for &sym in &buf[1..] {
        if let Some(child) = lzw.find_exact(prefix, sym) {
            prefix = child;
        } else {
            bits += code_bits;
            if lzw.next_code < 4096 {
                let inserted = lzw.next_code;
                lzw.insert(prefix, sym);
                if usize::from(inserted) >= (1usize << code_bits) && code_bits < 12 {
                    code_bits += 1;
                }
            } else {
                bits += code_bits; // clear code
                lzw.reset();
                code_bits = usize::from(mcs) + 1;
            }
            prefix = u16::from(sym);
        }
    }
    bits += code_bits * 2; // final prefix + EOI code
                           // Account for GIF 255-byte sub-block headers (~1 byte per 255 bytes).
    let raw_bytes = bits.div_ceil(8);
    (raw_bytes + raw_bytes / 255) * 8
}

/// Apply LZW-dictionary-guided lossy compression to a single indexed frame
/// buffer (optionally with an underlying `canvas_row_pixels` slice when
/// encoding a `frame_diff` sub-frame containing `transparent_idx`).
///
/// Updates `buf` in place (and writes the emitted opaque indices back into
/// `underlying_canvas` when provided so subsequent diff frames track the true
/// decoded canvas), returning the estimated GIF LZW bit cost of the resulting
/// buffer. Chromatic / highlight pixels are never altered.
#[allow(clippy::too_many_arguments)]
fn apply_lzw_lossy_buffer(
    buf: &mut [u8],
    desired_opaque: &[u8],
    underlying_canvas: Option<&mut [u8]>,
    width: usize,
    palette: &GlobalPalette,
    min_code_size: u8,
    params: &LossyParams,
    transparent_idx: Option<u8>,
) -> usize {
    if buf.is_empty() || params.is_noop() {
        return estimate_lzw_bits(buf, min_code_size);
    }
    let mcs = min_code_size.clamp(2, 8);
    let height = buf.len().checked_div(width).unwrap_or(1);
    let mut lzw = ShadowLzw::new(mcs);
    let mut code_bits = usize::from(mcs) + 1;
    let mut bits = code_bits; // initial clear code
    let mut prefix: Option<u16> = None;
    let mut err = 0.0_f32;
    let mut tonal_budget = params.tonal_rate;
    let mut despeckle_budget = params.despeckle_rate;
    let mut canvas = underlying_canvas;

    for i in 0..buf.len() {
        let x = i.checked_rem(width).unwrap_or(i);
        let y = i.checked_div(width).unwrap_or(0);
        if width > 0 && x == 0 {
            err = 0.0;
            // Reset tonal budget per scanline so identical rows substitute at the
            // same x-coordinates and preserve vertical LZW repetition.
            tonal_budget = params.tonal_rate;
        }

        let desired_idx = desired_opaque[i];
        let is_hl = palette.is_chromatic[usize::from(desired_idx)];
        let default_sym = buf[i];

        let (chosen_sym, next_prefix, tonal_cost, used_despeckle) = if is_hl {
            // Never alter spot highlight / chromatic pixels.
            err = 0.0;
            let next = prefix.and_then(|p| lzw.find_exact(p, default_sym));
            (default_sym, next, 0.0_f32, false)
        } else if Some(default_sym) == transparent_idx {
            // Preserve unchanged transparent pixels in diff sub-frames so we never
            // break transparent runs or re-dirty static canvas pixels.
            err = 0.0;
            let next = prefix.and_then(|p| lzw.find_exact(p, default_sym));
            (default_sym, next, 0.0_f32, false)
        } else {
            tonal_budget = (tonal_budget + params.tonal_rate).min(params.tonal_max_budget);
            despeckle_budget = (despeckle_budget + params.despeckle_rate).min(2.0);

            let desired_g = f32::from(palette.gray_value(desired_idx));
            let target = (desired_g + err).clamp(0.0, 255.0);

            if let Some(p) = prefix {
                // Always keep an exact LZW dictionary continuation at zero distortion.
                if let Some(child) = lzw.find_exact(p, default_sym) {
                    (default_sym, Some(child), 0.0, false)
                } else {
                    // 1. Tonal LZW dictionary search within palette-step-aware `max_tonal_err`
                    //    and per-pixel error budget.
                    let mut best: Option<(u8, u16, f32, f32)> = None; // (sym, child, target_dist, raw_err)
                    if params.max_tonal_err > 0.0 {
                        let mut c_node = lzw.first_child[usize::from(p)];
                        while c_node != ShadowLzw::NONE {
                            let sym = lzw.edge_sym[usize::from(c_node)];
                            let cand_g = if Some(sym) == transparent_idx {
                                canvas.as_ref().and_then(|cv| {
                                    if palette.is_chromatic[usize::from(cv[i])] {
                                        None
                                    } else {
                                        Some(f32::from(palette.gray_value(cv[i])))
                                    }
                                })
                            } else if palette.is_chromatic[usize::from(sym)] {
                                None
                            } else {
                                Some(f32::from(palette.gray_value(sym)))
                            };
                            if let Some(cg) = cand_g {
                                let d_raw = (cg - desired_g).abs();
                                if d_raw <= params.max_tonal_err && d_raw <= tonal_budget {
                                    let d_target = (cg - target).abs();
                                    if best.is_none_or(|b| d_target < b.2) {
                                        best = Some((sym, c_node, d_target, d_raw));
                                    }
                                }
                            }
                            c_node = lzw.next_sibling[usize::from(c_node)];
                        }
                    }

                    if let Some((sym, child, _, d_raw)) = best {
                        (sym, Some(child), d_raw, false)
                    } else {
                        // 2. Bounded LZW-guided isolated-pixel despeckling for wide-gap (2–4 level)
                        //    dithered content: flip a 1px speckle to its surrounding 1-step gray
                        //    only when doing so extends an existing LZW dictionary match.
                        let mut despeckled: Option<(u8, u16)> = None;
                        if params.despeckle_max_gap > 0
                            && despeckle_budget >= 1.0
                            && width >= 3
                            && x > 0
                            && x + 1 < width
                        {
                            let left = desired_opaque[i - 1];
                            let right = desired_opaque[i + 1];
                            if left == right
                                && left != desired_idx
                                && !palette.is_chromatic[usize::from(left)]
                                && palette.is_adjacent_gray(desired_idx, left)
                            {
                                let gap = palette
                                    .gray_value(desired_idx)
                                    .abs_diff(palette.gray_value(left));
                                if gap <= params.despeckle_max_gap {
                                    let top_same = y == 0 || desired_opaque[i - width] == left;
                                    let bot_same =
                                        y + 1 >= height || desired_opaque[i + width] == left;
                                    let vertical_line = y > 0
                                        && y + 1 < height
                                        && desired_opaque[i - width] == desired_idx
                                        && desired_opaque[i + width] == desired_idx;
                                    let isolated = (top_same && bot_same)
                                        || (params.despeckle_allow_3of4
                                            && !vertical_line
                                            && (top_same || bot_same));
                                    if isolated {
                                        if let Some(child) = lzw.find_exact(p, left) {
                                            despeckled = Some((left, child));
                                        }
                                    }
                                }
                            }
                        }

                        if let Some((sym, child)) = despeckled {
                            (sym, Some(child), 0.0, true)
                        } else {
                            // 3. Horizontal-run fallback for tonal palettes when within `run_tol`
                            //    and error budget.
                            let mut fallback = default_sym;
                            let mut fb_cost = 0.0_f32;
                            if params.run_tol > 0.0 && x > 0 {
                                let prev_sym = buf[i - 1];
                                let prev_g = if Some(prev_sym) == transparent_idx {
                                    canvas.as_ref().and_then(|cv| {
                                        if palette.is_chromatic[usize::from(cv[i])] {
                                            None
                                        } else {
                                            Some(f32::from(palette.gray_value(cv[i])))
                                        }
                                    })
                                } else if palette.is_chromatic[usize::from(prev_sym)] {
                                    None
                                } else {
                                    Some(f32::from(palette.gray_value(prev_sym)))
                                };
                                if let Some(pg) = prev_g {
                                    let d_raw = (pg - desired_g).abs();
                                    let d_target = (pg - target).abs();
                                    if d_raw <= params.run_tol
                                        && d_target <= params.max_tonal_err
                                        && d_raw <= tonal_budget
                                    {
                                        fallback = prev_sym;
                                        fb_cost = d_raw;
                                    }
                                }
                            }
                            let next = lzw.find_exact(p, fallback);
                            (fallback, next, fb_cost, false)
                        }
                    }
                }
            } else {
                (default_sym, None, 0.0, false)
            }
        };

        buf[i] = chosen_sym;
        if tonal_cost > 0.0 {
            tonal_budget = (tonal_budget - tonal_cost).max(0.0);
        }
        if used_despeckle {
            despeckle_budget = (despeckle_budget - 1.0).max(0.0);
        }

        // Track emitted color & propagate gently damped error for tonal gray pixels.
        if !is_hl {
            let emitted_g = if Some(chosen_sym) == transparent_idx {
                canvas
                    .as_ref()
                    .map(|c| f32::from(palette.gray_value(c[i])))
                    .unwrap_or_else(|| f32::from(palette.gray_value(desired_idx)))
            } else {
                if let Some(cv) = canvas.as_deref_mut() {
                    cv[i] = chosen_sym;
                }
                f32::from(palette.gray_value(chosen_sym))
            };
            if used_despeckle {
                err = 0.0;
            } else if params.max_tonal_err > 0.0 {
                let desired_g = f32::from(palette.gray_value(desired_idx));
                let target = (desired_g + err).clamp(0.0, 255.0);
                // Keep error diffusion strictly below half a palette step so tonal bias
                // stays balanced without flipping row-to-row neighbor choices as tol rises.
                let err_cap = (palette.tonal_step * 0.4).min(params.max_tonal_err * 0.25);
                err = ((target - emitted_g) * 0.5).clamp(-err_cap, err_cap);
            }
        } else if Some(chosen_sym) != transparent_idx {
            if let Some(cv) = canvas.as_deref_mut() {
                cv[i] = chosen_sym;
            }
        }

        // Advance shadow LZW state and accumulate exact bit cost.
        match (prefix, next_prefix) {
            (None, _) => {
                prefix = Some(u16::from(chosen_sym));
            }
            (Some(_), Some(child)) => {
                prefix = Some(child);
            }
            (Some(p), None) => {
                bits += code_bits;
                if lzw.next_code < 4096 {
                    let inserted = lzw.next_code;
                    lzw.insert(p, chosen_sym);
                    if usize::from(inserted) >= (1usize << code_bits) && code_bits < 12 {
                        code_bits += 1;
                    }
                } else {
                    bits += code_bits; // clear code
                    lzw.reset();
                    code_bits = usize::from(mcs) + 1;
                }
                prefix = Some(u16::from(chosen_sym));
            }
        }
    }
    bits += code_bits * 2; // final prefix + EOI code
    let raw_bytes = bits.div_ceil(8);
    (raw_bytes + raw_bytes / 255) * 8
}

/// Apply temporal hysteresis on indexed frames before diff bounding-box
/// computation so static and (when `absorb_changed` is true) nearly-unchanged
/// gray pixels stay identical to `prev_canvas` (preventing canvas-drift
/// dirty-bbox blowups and creating long transparent runs).
fn apply_lossy_temporal_hysteresis(
    cur: &mut [u8],
    prev_desired: &[u8],
    prev_canvas: &[u8],
    palette: &GlobalPalette,
    params: &LossyParams,
    absorb_changed: bool,
) {
    if params.max_tonal_err <= 0.0 && params.despeckle_max_gap == 0 {
        return;
    }
    let static_cap = params
        .max_tonal_err
        .max(f32::from(params.despeckle_max_gap));
    for ((c_px, &p_des), &p_can) in cur
        .iter_mut()
        .zip(prev_desired.iter())
        .zip(prev_canvas.iter())
    {
        if *c_px == p_can
            || palette.is_chromatic[usize::from(*c_px)]
            || palette.is_chromatic[usize::from(p_can)]
        {
            continue;
        }
        let d = (f32::from(palette.gray_value(*c_px)) - f32::from(palette.gray_value(p_can))).abs();
        if *c_px == p_des && d <= static_cap {
            // Source pixel is completely static vs the previous frame: keep the
            // already-committed canvas pixel so lossy drift never re-dirties it.
            *c_px = p_can;
        } else if absorb_changed && d <= params.temporal_tol {
            *c_px = p_can;
        }
    }
}

struct SubframeCandidate {
    left: u16,
    top: u16,
    width: u16,
    height: u16,
    sub_buf: Vec<u8>,
    canvas_sub: Option<Vec<u8>>,
    est_bits: usize,
}

#[allow(clippy::too_many_arguments)]
fn build_lossy_diff_subframe(
    cur_frame: &[u8],
    canvas: &[u8],
    ow: usize,
    oh: usize,
    transparent_idx: u8,
    palette: &GlobalPalette,
    min_code_size: u8,
    params: &LossyParams,
) -> SubframeCandidate {
    let mut min_x = ow;
    let mut min_y = oh;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut any_changed = false;

    for y in 0..oh {
        let row = y * ow;
        for x in 0..ow {
            let i = row + x;
            if cur_frame[i] != canvas[i] {
                any_changed = true;
                if x < min_x {
                    min_x = x;
                }
                if x > max_x {
                    max_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if y > max_y {
                    max_y = y;
                }
            }
        }
    }

    if !any_changed {
        return SubframeCandidate {
            left: 0,
            top: 0,
            width: 1,
            height: 1,
            sub_buf: vec![transparent_idx],
            canvas_sub: None,
            est_bits: estimate_lzw_bits(&[transparent_idx], min_code_size),
        };
    }

    let sub_w = max_x - min_x + 1;
    let sub_h = max_y - min_y + 1;
    let mut lossless_sub = vec![transparent_idx; sub_w * sub_h];
    let mut desired_sub = vec![0u8; sub_w * sub_h];
    let mut lossless_canvas_sub = vec![0u8; sub_w * sub_h];
    let mut lossy_canvas_sub = vec![0u8; sub_w * sub_h];

    for sy in 0..sub_h {
        let src_row = (min_y + sy) * ow + min_x;
        let dst_row = sy * sub_w;
        for sx in 0..sub_w {
            let si = src_row + sx;
            let di = dst_row + sx;
            let v = cur_frame[si];
            desired_sub[di] = v;
            lossy_canvas_sub[di] = canvas[si];
            if v != canvas[si] {
                lossless_sub[di] = v;
                lossless_canvas_sub[di] = v;
            } else {
                lossless_canvas_sub[di] = canvas[si];
            }
        }
    }

    let lossless_bits = estimate_lzw_bits(&lossless_sub, min_code_size);
    let mut lossy_sub = lossless_sub.clone();
    let lossy_bits = apply_lzw_lossy_buffer(
        &mut lossy_sub,
        &desired_sub,
        Some(&mut lossy_canvas_sub),
        sub_w,
        palette,
        min_code_size,
        params,
        Some(transparent_idx),
    );

    if lossy_bits < lossless_bits {
        SubframeCandidate {
            left: min_x as u16,
            top: min_y as u16,
            width: sub_w as u16,
            height: sub_h as u16,
            sub_buf: lossy_sub,
            canvas_sub: Some(lossy_canvas_sub),
            est_bits: lossy_bits,
        }
    } else {
        SubframeCandidate {
            left: min_x as u16,
            top: min_y as u16,
            width: sub_w as u16,
            height: sub_h as u16,
            sub_buf: lossless_sub,
            canvas_sub: Some(lossless_canvas_sub),
            est_bits: lossless_bits,
        }
    }
}

#[derive(Clone)]
struct DiffFrameData {
    left: u16,
    top: u16,
    width: u16,
    height: u16,
    transparent: Option<u8>,
    buf: Vec<u8>,
}

/// Build a full sequence of `frame_diff` frames (Frame 0 + cropped diff sub-frames)
/// and return `(frames, total_estimated_bits)`.
///
/// When `params` is `None`, encodes the exact lossless diff sequence.
/// When `params` is `Some(p)`, runs spatial lossy compression and optionally
/// temporal hysteresis (`absorb_changed`) while tracking `prev_desired` so
/// static pixels never fail hysteresis due to canvas drift.
#[allow(clippy::too_many_arguments)]
fn build_diff_sequence(
    frames: &[Vec<u8>],
    ow: usize,
    oh: usize,
    transparent_idx: u8,
    palette: &GlobalPalette,
    min_code_size: u8,
    params: Option<&LossyParams>,
    absorb_changed: bool,
) -> (Vec<DiffFrameData>, usize) {
    let mut out = Vec::with_capacity(frames.len());
    let mut total_bits = 0usize;

    // Frame 0: full canvas.
    let mut frame0_buf = frames[0].clone();
    let frame0_orig_bits = estimate_lzw_bits(&frame0_buf, min_code_size);
    let mut frame0_bits = frame0_orig_bits;
    if let Some(p) = params {
        let mut cand0 = frame0_buf.clone();
        let cand_bits = apply_lzw_lossy_buffer(
            &mut cand0,
            &frame0_buf,
            None,
            ow,
            palette,
            min_code_size,
            p,
            None,
        );
        if cand_bits < frame0_orig_bits {
            frame0_buf = cand0;
            frame0_bits = cand_bits;
        }
    }
    let mut canvas = frame0_buf.clone();
    let mut prev_desired = frames[0].clone();
    total_bits += frame0_bits;
    out.push(DiffFrameData {
        left: 0,
        top: 0,
        width: ow as u16,
        height: oh as u16,
        transparent: None,
        buf: frame0_buf,
    });

    for raw_cur in frames.iter().skip(1) {
        if let Some(p) = params {
            let mut cur = raw_cur.clone();
            apply_lossy_temporal_hysteresis(
                &mut cur,
                &prev_desired,
                &canvas,
                palette,
                p,
                absorb_changed,
            );
            let sub = build_lossy_diff_subframe(
                &cur,
                &canvas,
                ow,
                oh,
                transparent_idx,
                palette,
                min_code_size,
                p,
            );
            if let Some(canvas_sub) = &sub.canvas_sub {
                let min_x = usize::from(sub.left);
                let min_y = usize::from(sub.top);
                let sub_w = usize::from(sub.width);
                let sub_h = usize::from(sub.height);
                for sy in 0..sub_h {
                    let src_row = (min_y + sy) * ow + min_x;
                    let dst_row = sy * sub_w;
                    canvas[src_row..src_row + sub_w]
                        .copy_from_slice(&canvas_sub[dst_row..dst_row + sub_w]);
                }
            }
            prev_desired.clone_from(raw_cur);
            total_bits += sub.est_bits;
            out.push(DiffFrameData {
                left: sub.left,
                top: sub.top,
                width: sub.width,
                height: sub.height,
                transparent: Some(transparent_idx),
                buf: sub.sub_buf,
            });
        } else {
            let mut min_x = ow;
            let mut min_y = oh;
            let mut max_x = 0usize;
            let mut max_y = 0usize;
            let mut any_changed = false;

            for y in 0..oh {
                let row = y * ow;
                for x in 0..ow {
                    let i = row + x;
                    if raw_cur[i] != canvas[i] {
                        any_changed = true;
                        if x < min_x {
                            min_x = x;
                        }
                        if x > max_x {
                            max_x = x;
                        }
                        if y < min_y {
                            min_y = y;
                        }
                        if y > max_y {
                            max_y = y;
                        }
                    }
                }
            }

            if !any_changed {
                let patch = vec![transparent_idx];
                total_bits += estimate_lzw_bits(&patch, min_code_size);
                out.push(DiffFrameData {
                    left: 0,
                    top: 0,
                    width: 1,
                    height: 1,
                    transparent: Some(transparent_idx),
                    buf: patch,
                });
                continue;
            }

            let sub_w = max_x - min_x + 1;
            let sub_h = max_y - min_y + 1;
            let mut sub_buf = vec![transparent_idx; sub_w * sub_h];
            for sy in 0..sub_h {
                let src_row = (min_y + sy) * ow + min_x;
                let dst_row = sy * sub_w;
                for sx in 0..sub_w {
                    let si = src_row + sx;
                    let v = raw_cur[si];
                    if v != canvas[si] {
                        sub_buf[dst_row + sx] = v;
                        canvas[si] = v;
                    }
                }
            }
            total_bits += estimate_lzw_bits(&sub_buf, min_code_size);
            out.push(DiffFrameData {
                left: min_x as u16,
                top: min_y as u16,
                width: sub_w as u16,
                height: sub_h as u16,
                transparent: Some(transparent_idx),
                buf: sub_buf,
            });
        }
    }

    (out, total_bits)
}

/// Encode [`RecordedGifFrames`] into a complete GIF89a byte vector using `options`.
///
/// When `options` matches [`GifOptimizeOptions::default_for_fps`], the returned
/// bytes are identical byte-for-byte to [`crate::MemoryGifEncoder`].
pub fn encode_gif_optimized(
    recorded: &RecordedGifFrames,
    options: &GifOptimizeOptions,
) -> Result<Vec<u8>, String> {
    if recorded.width == 0 || recorded.height == 0 {
        return Err("GIF dimensions must be non-zero".to_string());
    }
    if recorded.frames.is_empty() {
        return Err("Cannot encode GIF with 0 frames".to_string());
    }

    let opts = options.normalized();
    let (out_w, out_h) = opts.output_dimensions(recorded.width, recorded.height);
    if out_w > u32::from(u16::MAX) || out_h > u32::from(u16::MAX) {
        return Err(format!(
            "Scaled GIF dimensions {out_w}x{out_h} exceed GIF limit"
        ));
    }

    let step = usize::from(opts.frame_skip);
    let kept_indices: Vec<usize> = (0..recorded.frames.len()).step_by(step).collect();

    // Fast/exact legacy path: reproduces MemoryGifEncoder byte-for-byte on defaults.
    if opts.uses_legacy_rgba_encoder() {
        let mut encoder = gif::Encoder::new(Vec::new(), out_w as u16, out_h as u16, &[])
            .map_err(|e| format!("cannot create GIF encoder: {e}"))?;
        encoder
            .set_repeat(opts.loop_count.to_gif_repeat())
            .map_err(|e| format!("cannot set GIF repeat: {e}"))?;

        for &idx in &kept_indices {
            let mut pixels = scale_rgba_nearest(
                &recorded.frames[idx],
                recorded.width,
                recorded.height,
                opts.scale,
            );
            let mut frame = gif::Frame::from_rgba(out_w as u16, out_h as u16, &mut pixels);
            frame.delay = opts.delay_cs;
            frame.dispose = gif::DisposalMethod::Any;
            encoder
                .write_frame(&frame)
                .map_err(|e| format!("write_frame failed: {e}"))?;
        }
        return encoder
            .into_inner()
            .map_err(|e| format!("cannot finalize GIF: {e}"));
    }

    // Optimized indexed path: Hipparchia-aware quantization/dithering with spot
    // highlight preservation, compact Global Color Table, optional lossy
    // LZW-friendly compression, integer scaling, and optional lossless frame differencing.
    let w = recorded.width;
    let h = recorded.height;
    let pixel_count = (w as usize) * (h as usize);

    let mut processed_rgba: Vec<Vec<u8>> = Vec::with_capacity(kept_indices.len());
    let mut highlight_mask = vec![0u8; pixel_count];

    for &idx in &kept_indices {
        let mut rgba = recorded.frames[idx].clone();
        for (p_idx, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
            highlight_mask[p_idx] = if is_achromatic([px[0], px[1], px[2]]) {
                0
            } else {
                255
            };
        }

        match opts.dither {
            GifDither::Floyd => {
                apply_with_mask_levels(
                    &mut rgba,
                    Some(&highlight_mask),
                    w,
                    h,
                    DitherAlgorithm::Floyd,
                    opts.colors,
                    (0, 0),
                );
            }
            GifDither::Bayer => {
                apply_with_mask_levels(
                    &mut rgba,
                    Some(&highlight_mask),
                    w,
                    h,
                    DitherAlgorithm::Bayer,
                    opts.colors,
                    (0, 0),
                );
            }
            GifDither::BlueNoise => {
                apply_with_mask_levels(
                    &mut rgba,
                    Some(&highlight_mask),
                    w,
                    h,
                    DitherAlgorithm::BlueNoise,
                    opts.colors,
                    (0, 0),
                );
            }
            GifDither::None => {
                if opts.colors < 128 {
                    quantize_gray_nearest(&mut rgba, &highlight_mask, opts.colors);
                }
            }
        }
        processed_rgba.push(rgba);
    }

    let palette = GlobalPalette::build(&processed_rgba, opts.frame_diff);

    let mut indexed_frames: Vec<Vec<u8>> = processed_rgba
        .iter()
        .map(|rgba| {
            rgba.as_chunks::<4>()
                .0
                .iter()
                .map(|px| palette.map_rgb([px[0], px[1], px[2]]))
                .collect()
        })
        .collect();

    let min_code_size = gif_min_code_size(palette.entries.len());
    let lossy_ladder = build_lossy_ladder(&palette, opts.lossy);

    // When `frame_diff` is off, run shadow-LZW lossy compression at native
    // resolution so scaled pixels remain crisp NxN blocks. Evaluates the nested
    // checkpoint ladder <= `opts.lossy` per frame and keeps the smallest LZW
    // result so raising `lossy` is non-increasing and never inflates a frame
    // above its lossless baseline.
    if !opts.frame_diff {
        if !lossy_ladder.is_empty() {
            for frame in &mut indexed_frames {
                let desired = frame.clone();
                let mut best_bits = estimate_lzw_bits(&desired, min_code_size);
                let mut best_buf: Option<Vec<u8>> = None;
                let mut scratch = vec![0u8; desired.len()];
                for params in &lossy_ladder {
                    scratch.copy_from_slice(&desired);
                    let cand_bits = apply_lzw_lossy_buffer(
                        &mut scratch,
                        &desired,
                        None,
                        w as usize,
                        &palette,
                        min_code_size,
                        params,
                        None,
                    );
                    if cand_bits < best_bits {
                        best_bits = cand_bits;
                        best_buf = Some(scratch.clone());
                    }
                }
                if let Some(best) = best_buf {
                    *frame = best;
                }
            }
        }

        let scaled_frames: Vec<Vec<u8>> = if opts.scale > 1 {
            indexed_frames
                .iter()
                .map(|f| scale_indexed_nearest(f, w, h, opts.scale))
                .collect()
        } else {
            indexed_frames
        };

        let mut encoder =
            gif::Encoder::new(Vec::new(), out_w as u16, out_h as u16, &palette.palette_rgb)
                .map_err(|e| format!("cannot create GIF encoder: {e}"))?;
        encoder
            .set_repeat(opts.loop_count.to_gif_repeat())
            .map_err(|e| format!("cannot set GIF repeat: {e}"))?;
        for buf in &scaled_frames {
            let mut frame = gif::Frame {
                width: out_w as u16,
                height: out_h as u16,
                delay: opts.delay_cs,
                dispose: gif::DisposalMethod::Any,
                buffer: Cow::Borrowed(buf),
                ..Default::default()
            };
            frame.palette = None;
            frame.transparent = None;
            encoder
                .write_frame(&frame)
                .map_err(|e| format!("write_frame failed: {e}"))?;
        }
        return encoder
            .into_inner()
            .map_err(|e| format!("cannot finalize GIF: {e}"));
    }

    let transparent_idx = palette
        .transparent_idx
        .expect("transparent index reserved when frame_diff is enabled");
    let nw = w as usize;
    let nh = h as usize;
    let scale_u16 = u16::from(opts.scale);

    let encode_diff_frames = |diff_frames: &[DiffFrameData]| -> Result<Vec<u8>, String> {
        let mut enc =
            gif::Encoder::new(Vec::new(), out_w as u16, out_h as u16, &palette.palette_rgb)
                .map_err(|e| format!("cannot create GIF encoder: {e}"))?;
        enc.set_repeat(opts.loop_count.to_gif_repeat())
            .map_err(|e| format!("cannot set GIF repeat: {e}"))?;
        for df in diff_frames {
            let (left, top, width, height, buf) = if opts.scale > 1
                && !(df.width == 1
                    && df.height == 1
                    && df.transparent == Some(transparent_idx)
                    && df.buf.first() == Some(&transparent_idx))
            {
                let scaled = scale_indexed_nearest(
                    &df.buf,
                    u32::from(df.width),
                    u32::from(df.height),
                    opts.scale,
                );
                (
                    df.left * scale_u16,
                    df.top * scale_u16,
                    df.width * scale_u16,
                    df.height * scale_u16,
                    Cow::Owned(scaled),
                )
            } else {
                (
                    df.left,
                    df.top,
                    df.width,
                    df.height,
                    Cow::Borrowed(df.buf.as_slice()),
                )
            };
            let frame = gif::Frame {
                left,
                top,
                width,
                height,
                delay: opts.delay_cs,
                dispose: gif::DisposalMethod::Keep,
                transparent: df.transparent,
                palette: None,
                buffer: buf,
                ..Default::default()
            };
            enc.write_frame(&frame)
                .map_err(|e| format!("write_frame failed: {e}"))?;
        }
        enc.into_inner()
            .map_err(|e| format!("cannot finalize GIF: {e}"))
    };

    if !lossy_ladder.is_empty() {
        // Evaluate the lossless diff baseline plus the nested checkpoint ladder
        // (both spatial-only and temporal-hysteresis modes) at native resolution
        // so scaled pixels stay sharp NxN blocks and `frame_diff + lossy` is
        // non-increasing and never inflates above `lossy = 0`.
        let (lossless_seq, lossless_bits) = build_diff_sequence(
            &indexed_frames,
            nw,
            nh,
            transparent_idx,
            &palette,
            min_code_size,
            None,
            false,
        );
        let mut best_seq = lossless_seq.clone();
        let mut best_bits = lossless_bits;
        let mut used_lossy = false;

        for params in &lossy_ladder {
            let (spatial_seq, spatial_bits) = build_diff_sequence(
                &indexed_frames,
                nw,
                nh,
                transparent_idx,
                &palette,
                min_code_size,
                Some(params),
                false,
            );
            if spatial_bits < best_bits {
                best_seq = spatial_seq;
                best_bits = spatial_bits;
                used_lossy = true;
            }
            if params.temporal_tol > 0.0 {
                let (hyst_seq, hyst_bits) = build_diff_sequence(
                    &indexed_frames,
                    nw,
                    nh,
                    transparent_idx,
                    &palette,
                    min_code_size,
                    Some(params),
                    true,
                );
                if hyst_bits < best_bits {
                    best_seq = hyst_seq;
                    best_bits = hyst_bits;
                    used_lossy = true;
                }
            }
        }

        let best_bytes = encode_diff_frames(&best_seq)?;
        // When estimated savings are modest (< 8%), verify against exact lossless
        // GIF bytes so minor LZW clear-code boundary differences never inflate size.
        if used_lossy && best_bits.saturating_mul(100) >= lossless_bits.saturating_mul(92) {
            let lossless_bytes = encode_diff_frames(&lossless_seq)?;
            if lossless_bytes.len() <= best_bytes.len() {
                return Ok(lossless_bytes);
            }
        }
        return Ok(best_bytes);
    }

    let (diff_frames, _) = build_diff_sequence(
        &indexed_frames,
        nw,
        nh,
        transparent_idx,
        &palette,
        min_code_size,
        None,
        false,
    );
    encode_diff_frames(&diff_frames)
}

fn format_kb_short(bytes: usize) -> String {
    format!("{:.1} KB", bytes as f64 / 1024.0)
}

fn describe_options(opts: &GifOptimizeOptions) -> String {
    let mut parts = Vec::new();
    if opts.frame_diff {
        parts.push("diff on".to_string());
    }
    parts.push(format!("{} colors", opts.colors));
    if opts.frame_skip > 1 {
        parts.push(format!("every {}f", opts.frame_skip));
    }
    if opts.lossy > 0 {
        parts.push(format!("lossy {}", opts.lossy));
    }
    if opts.dither != GifDither::None {
        parts.push(format!("dither {}", opts.dither.label()));
    }
    parts.join(", ")
}

/// Search optimization settings in a quality-preserving order to fit the GIF
/// within `target_bytes`:
/// 1. Current settings as-is
/// 2. Lossless frame differencing (`frame_diff = true`)
/// 3. Fewer gray levels (keeping spot highlight intact)
/// 4. Light-to-moderate lossy compression
/// 5. Frame skipping (2, 3, 4; adjusting delay proportionally to preserve speed)
///    paired with progressively fewer colors and stronger lossy compression
///
/// Always reports what settings it chose and whether the result fits.
pub fn fit_gif_to_target_size(
    recorded: &RecordedGifFrames,
    base_options: &GifOptimizeOptions,
    target_bytes: usize,
) -> Result<TargetSizeResult, String> {
    if target_bytes == 0 {
        return Err("Target size must be greater than 0 bytes".to_string());
    }

    let base = base_options.normalized();
    let base_bytes = encode_gif_optimized(recorded, &base)?;
    if base_bytes.len() <= target_bytes {
        let file_size = base_bytes.len();
        return Ok(TargetSizeResult {
            options: base,
            bytes: base_bytes,
            file_size,
            target_bytes,
            fits: true,
            summary: format!(
                "Already fits ({} <= {})",
                format_kb_short(file_size),
                format_kb_short(target_bytes),
            ),
        });
    }

    let mut best_opts = base;
    let mut best_bytes = base_bytes;

    let mut candidates: Vec<GifOptimizeOptions> = Vec::new();
    let mut push_candidate = |cand: GifOptimizeOptions| {
        let c = cand.normalized();
        if c != base && !candidates.contains(&c) {
            candidates.push(c);
        }
    };

    // Stage 1: lossless frame differencing first.
    let mut lossless = base;
    lossless.frame_diff = true;
    push_candidate(lossless);

    // Stage 2: fewer gray levels (lossless diff on).
    for &c in &[64u8, 32, 16, 8, 4] {
        if c < base.colors {
            let mut opt = lossless;
            opt.colors = c;
            push_candidate(opt);
        }
    }

    // Stage 3: palette-aware lossy + fewer gray levels (still keeping all frames).
    // Each (colors, lossy) pair sits in an active tolerance regime under the
    // palette-step-aware lossy curve (and isolated-pixel despeckler for <= 4 colors).
    for &(c, lossy) in &[(32u8, 35u8), (16, 35), (16, 75), (8, 80), (4, 100)] {
        let mut opt = lossless;
        opt.colors = base.colors.min(c);
        opt.lossy = base.lossy.max(lossy);
        push_candidate(opt);
    }

    // Stage 4: frame skipping (2, 3, 4) with proportional delay scaling.
    if recorded.frames.len() > 1 {
        for skip in 2u8..=4 {
            if skip <= base.frame_skip {
                continue;
            }
            let delay_cs = scale_delay_for_frame_skip(base.delay_cs, base.frame_skip, skip);
            let mut skipped_base = lossless;
            skipped_base.frame_skip = skip;
            skipped_base.delay_cs = delay_cs;

            for &(c, lossy) in &[
                (base.colors.min(32), base.lossy),
                (base.colors.min(16), base.lossy.max(35)),
                (base.colors.min(8), base.lossy.max(75)),
                (base.colors.min(4), base.lossy.max(110)),
            ] {
                let mut opt = skipped_base;
                opt.colors = c;
                opt.lossy = lossy;
                push_candidate(opt);
            }
        }
    }

    // Stage 5: aggressive fallback (2 colors + active high-lossy despeckling at max skip).
    let max_skip = if recorded.frames.len() > 1 {
        4u8.max(base.frame_skip)
    } else {
        base.frame_skip
    };
    let max_skip_delay = scale_delay_for_frame_skip(base.delay_cs, base.frame_skip, max_skip);
    for &lossy in &[120u8, 200] {
        let mut opt = lossless;
        opt.frame_skip = max_skip;
        opt.delay_cs = max_skip_delay;
        opt.colors = base.colors.min(2);
        opt.lossy = base.lossy.max(lossy);
        push_candidate(opt);
    }

    for cand in candidates {
        let encoded = encode_gif_optimized(recorded, &cand)?;
        if encoded.len() < best_bytes.len() {
            best_bytes = encoded.clone();
            best_opts = cand;
        }
        if encoded.len() <= target_bytes {
            let file_size = encoded.len();
            return Ok(TargetSizeResult {
                options: cand,
                bytes: encoded,
                file_size,
                target_bytes,
                fits: true,
                summary: format!(
                    "Fitted {} <= {} ({})",
                    format_kb_short(file_size),
                    format_kb_short(target_bytes),
                    describe_options(&cand),
                ),
            });
        }
    }

    let file_size = best_bytes.len();
    Ok(TargetSizeResult {
        options: best_opts,
        bytes: best_bytes,
        file_size,
        target_bytes,
        fits: false,
        summary: format!(
            "Could not fit {} (smallest: {} with {})",
            format_kb_short(target_bytes),
            format_kb_short(file_size),
            describe_options(&best_opts),
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gif::MemoryGifEncoder;
    use std::io::Cursor;

    /// Build a synthetic multi-frame Hipparchia-style animation with a smooth
    /// moving gray gradient and a pure Green spot highlight rectangle.
    fn make_test_recording(width: u32, height: u32, frames: usize, fps: u16) -> RecordedGifFrames {
        let mut rec = RecordedGifFrames::new(width, height, fps).unwrap();
        let w = width as usize;
        let h = height as usize;
        for f in 0..frames {
            let mut rgba = vec![0u8; w * h * 4];
            let shift = (f * 3) % w;
            for y in 0..h {
                for x in 0..w {
                    let i = (y * w + x) * 4;
                    // Stationary highlight square in top-left corner
                    if (4..12).contains(&x) && (4..12).contains(&y) {
                        rgba[i] = 0;
                        rgba[i + 1] = 255;
                        rgba[i + 2] = 0;
                        rgba[i + 3] = 255;
                    } else if x >= w / 2 {
                        // Moving rich gradient on the right half
                        let level = ((((x + shift) * 127) / w) + (y * 127) / h) % 128;
                        let g = ((level as f32) * 255.0 / 127.0).round() as u8;
                        rgba[i] = g;
                        rgba[i + 1] = g;
                        rgba[i + 2] = g;
                        rgba[i + 3] = 255;
                    } else {
                        // Static background gradient on the left half
                        let level = ((x * 63) / w + (y * 63) / h) % 128;
                        let g = ((level as f32) * 255.0 / 127.0).round() as u8;
                        rgba[i] = g;
                        rgba[i + 1] = g;
                        rgba[i + 2] = g;
                        rgba[i + 3] = 255;
                    }
                }
            }
            rec.push_frame(rgba).unwrap();
        }
        rec
    }

    fn decode_gif_all_frames(bytes: &[u8]) -> (u32, u32, Vec<(u16, Vec<u8>)>) {
        use image::codecs::gif::GifDecoder;
        use image::AnimationDecoder;

        let decoder = GifDecoder::new(Cursor::new(bytes)).expect("decode gif");
        let frames = decoder
            .into_frames()
            .collect_frames()
            .expect("collect frames");
        let mut w = 0;
        let mut h = 0;
        let mut out = Vec::with_capacity(frames.len());
        for f in frames {
            let (num, den) = f.delay().numer_denom_ms();
            let delay_ms = num.checked_div(den).unwrap_or(0) as u16;
            let buf = f.into_buffer();
            w = buf.width();
            h = buf.height();
            out.push((delay_ms, buf.into_raw()));
        }
        (w, h, out)
    }

    #[test]
    fn defaults_match_memory_gif_encoder_byte_for_byte() {
        let rec = make_test_recording(32, 32, 8, 15);
        let mut legacy = MemoryGifEncoder::new(32, 32, 15).unwrap();
        for f in &rec.frames {
            legacy.add_frame(f).unwrap();
        }
        let legacy_bytes = legacy.finish().unwrap();

        let opts = GifOptimizeOptions::default_for_fps(15);
        assert!(opts.is_default_for_fps(15));
        let opt_bytes = encode_gif_optimized(&rec, &opts).unwrap();
        assert_eq!(
            opt_bytes, legacy_bytes,
            "default optimize options must match MemoryGifEncoder byte-for-byte"
        );
    }

    #[test]
    fn frame_skipping_reduces_frame_count_and_file_size() {
        let rec = make_test_recording(48, 48, 16, 15);
        let mut prev_size = usize::MAX;
        for skip in [1u8, 2, 3, 4] {
            let mut opts = GifOptimizeOptions::default_for_fps(15);
            opts.frame_skip = skip;
            let bytes = encode_gif_optimized(&rec, &opts).unwrap();
            let (_, _, decoded) = decode_gif_all_frames(&bytes);
            assert_eq!(decoded.len(), opts.output_frame_count(16));
            assert!(
                bytes.len() <= prev_size,
                "skip={skip} size {} should be <= previous size {prev_size}",
                bytes.len()
            );
            prev_size = bytes.len();
        }
    }

    #[test]
    fn color_reduction_and_dithering_preserve_spot_highlight_color() {
        let rec = make_test_recording(32, 32, 4, 15);
        for dither in [
            GifDither::None,
            GifDither::Floyd,
            GifDither::Bayer,
            GifDither::BlueNoise,
        ] {
            for colors in [2u8, 4, 8, 16, 64, 128] {
                let mut opts = GifOptimizeOptions::default_for_fps(15);
                opts.colors = colors;
                opts.dither = dither;
                let bytes = encode_gif_optimized(&rec, &opts).unwrap();
                let (w, h, decoded) = decode_gif_all_frames(&bytes);
                assert_eq!((w, h), (32, 32));
                assert_eq!(decoded.len(), 4);

                for (_, rgba) in &decoded {
                    // Highlight pixel inside (4..12, 4..12) must remain exact #00ff00
                    let hl = (8 * 32 + 8) * 4;
                    assert_eq!(
                        &rgba[hl..hl + 4],
                        &[0, 255, 0, 255],
                        "highlight lost for colors={colors}, dither={dither:?}"
                    );
                    // Non-highlight pixels must be achromatic gray
                    let g = (20 * 32 + 20) * 4;
                    assert_eq!(rgba[g], rgba[g + 1]);
                    assert_eq!(rgba[g + 1], rgba[g + 2]);
                }
            }
        }
    }

    #[test]
    fn blue_noise_static_region_is_identical_across_frames_and_matches_dither_rs() {
        assert_eq!(GifDither::from_u8(0), Some(GifDither::None));
        assert_eq!(GifDither::from_u8(1), Some(GifDither::Floyd));
        assert_eq!(GifDither::from_u8(2), Some(GifDither::Bayer));
        assert_eq!(GifDither::from_u8(3), Some(GifDither::BlueNoise));
        assert_eq!(GifDither::from_u8(4), None);
        assert_eq!(GifDither::BlueNoise.as_u8(), 3);
        assert_eq!(GifDither::BlueNoise.label(), "BlueNoise");

        // 64x64 scene: static vertical gradient + stationary green highlight square
        // in the top rows + a moving white foreground circle in middle rows (y in [22, 42]).
        let (w, h) = (64usize, 64usize);
        let mut rec = RecordedGifFrames::new(w as u32, h as u32, 15).unwrap();
        let circle_xs = [16.0_f32, 32.0, 48.0];
        for &cx in &circle_xs {
            let mut rgba = vec![0u8; w * h * 4];
            for y in 0..h {
                let level = ((y as f32 / h as f32) * 127.0) as u8;
                let g = ((level as f32 / 127.0) * 255.0 + 0.5).floor() as u8;
                for x in 0..w {
                    let i = (y * w + x) * 4;
                    let dx = x as f32 + 0.5 - cx;
                    let dy = y as f32 + 0.5 - 32.0;
                    if (4..12).contains(&x) && (4..12).contains(&y) {
                        rgba[i] = 0;
                        rgba[i + 1] = 255;
                        rgba[i + 2] = 0;
                        rgba[i + 3] = 255;
                    } else if dx * dx + dy * dy <= 10.0 * 10.0 {
                        rgba[i] = 255;
                        rgba[i + 1] = 255;
                        rgba[i + 2] = 255;
                        rgba[i + 3] = 255;
                    } else {
                        rgba[i] = g;
                        rgba[i + 1] = g;
                        rgba[i + 2] = g;
                        rgba[i + 3] = 255;
                    }
                }
            }
            rec.push_frame(rgba).unwrap();
        }

        // Rows strictly above (y < 18) and strictly below (y >= 46) the moving circle.
        let top_end = 18 * w * 4;
        let bottom_start = 46 * w * 4;

        // Where contracts coincide (2..=16 colors, scale=1, lossy=0, frame_skip=1),
        // decoded GIF pixels must match crate::dither::apply_with_mask byte-for-byte.
        for frame_diff in [false, true] {
            for colors in [2u8, 3, 4, 8, 16] {
                let mut opts = GifOptimizeOptions::default_for_fps(15);
                opts.colors = colors;
                opts.dither = GifDither::BlueNoise;
                opts.frame_diff = frame_diff;

                let bytes = encode_gif_optimized(&rec, &opts).unwrap();
                let (dw, dh, decoded) = decode_gif_all_frames(&bytes);
                assert_eq!((dw, dh), (w as u32, h as u32));
                assert_eq!(decoded.len(), rec.frames.len());

                for f in 1..decoded.len() {
                    assert_eq!(
                        &decoded[f].1[..top_end],
                        &decoded[0].1[..top_end],
                        "BlueNoise altered static top region on frame {f} (colors={colors}, frame_diff={frame_diff})"
                    );
                    assert_eq!(
                        &decoded[f].1[bottom_start..],
                        &decoded[0].1[bottom_start..],
                        "BlueNoise altered static bottom region on frame {f} (colors={colors}, frame_diff={frame_diff})"
                    );
                }

                for (f, (_, decoded_rgba)) in decoded.iter().enumerate() {
                    let mut expected = rec.frames[f].clone();
                    let mask: Vec<u8> = expected
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|px| {
                            if px[0] == px[1] && px[1] == px[2] {
                                0
                            } else {
                                255
                            }
                        })
                        .collect();
                    crate::dither::apply_with_mask(
                        &mut expected,
                        Some(&mask),
                        w as u32,
                        h as u32,
                        DitherAlgorithm::BlueNoise,
                        colors,
                    );
                    assert_eq!(
                        decoded_rgba, &expected,
                        "optimizer BlueNoise diverged from dither.rs on frame {f} (colors={colors}, frame_diff={frame_diff})"
                    );
                }
            }
        }

        // Also verify the extended 2..=128 gray-level contract of the Optimize tab.
        for colors in [32u8, 64, 128] {
            let mut opts = GifOptimizeOptions::default_for_fps(15);
            opts.colors = colors;
            opts.dither = GifDither::BlueNoise;
            let bytes = encode_gif_optimized(&rec, &opts).unwrap();
            let (_, _, decoded) = decode_gif_all_frames(&bytes);
            assert_eq!(decoded.len(), rec.frames.len());
            for f in 1..decoded.len() {
                assert_eq!(&decoded[f].1[..top_end], &decoded[0].1[..top_end]);
                assert_eq!(&decoded[f].1[bottom_start..], &decoded[0].1[bottom_start..]);
            }
            for (_, decoded_rgba) in &decoded {
                let hl = (8 * w + 8) * 4;
                assert_eq!(&decoded_rgba[hl..hl + 4], &[0, 255, 0, 255]);
            }
        }
    }

    #[test]
    fn fewer_colors_shrink_or_keep_size() {
        let rec = make_test_recording(64, 64, 10, 15);
        let mut opts128 = GifOptimizeOptions::default_for_fps(15);
        opts128.colors = 128;
        opts128.frame_diff = false;
        let bytes_default = encode_gif_optimized(&rec, &opts128).unwrap();

        let mut opts16 = opts128;
        opts16.colors = 16;
        let bytes16 = encode_gif_optimized(&rec, &opts16).unwrap();

        let mut opts4 = opts128;
        opts4.colors = 4;
        let bytes4 = encode_gif_optimized(&rec, &opts4).unwrap();

        let mut opts2 = opts128;
        opts2.colors = 2;
        let bytes2 = encode_gif_optimized(&rec, &opts2).unwrap();

        assert!(bytes16.len() < bytes_default.len());
        assert!(bytes4.len() <= bytes16.len());
        assert!(bytes2.len() <= bytes4.len());
    }

    #[test]
    fn integer_scale_multiplies_dimensions_with_sharp_pixels() {
        let rec = make_test_recording(16, 12, 2, 15);
        for scale in [1u8, 2, 3, 4] {
            let mut opts = GifOptimizeOptions::default_for_fps(15);
            opts.scale = scale;
            opts.colors = 16;
            let bytes = encode_gif_optimized(&rec, &opts).unwrap();
            let (w, h, decoded) = decode_gif_all_frames(&bytes);
            assert_eq!((w, h), (16 * u32::from(scale), 12 * u32::from(scale)));
            // Highlight square at source (4..12, 4..12) scales cleanly to exact blocks
            let s = scale as usize;
            let px_rgba = &decoded[0].1;
            for sy in 0..s {
                for sx in 0..s {
                    let x = 6 * s + sx;
                    let y = 6 * s + sy;
                    let i = (y * w as usize + x) * 4;
                    assert_eq!(&px_rgba[i..i + 4], &[0, 255, 0, 255]);
                }
            }
        }
    }

    #[test]
    fn frame_differencing_is_lossless_and_shrinks_partially_static_gif() {
        let rec = make_test_recording(64, 64, 12, 15);
        let mut no_diff = GifOptimizeOptions::default_for_fps(15);
        no_diff.colors = 32;
        no_diff.frame_diff = false;
        let bytes_no_diff = encode_gif_optimized(&rec, &no_diff).unwrap();

        let mut with_diff = no_diff;
        with_diff.frame_diff = true;
        let bytes_diff = encode_gif_optimized(&rec, &with_diff).unwrap();

        assert!(
            bytes_diff.len() < bytes_no_diff.len(),
            "frame_diff ({}) should shrink partially static GIF ({})",
            bytes_diff.len(),
            bytes_no_diff.len()
        );

        // Decoded RGBA pixels must match frame-by-frame (100% lossless)
        let (_, _, f_plain) = decode_gif_all_frames(&bytes_no_diff);
        let (_, _, f_diff) = decode_gif_all_frames(&bytes_diff);
        assert_eq!(f_plain.len(), f_diff.len());
        for (i, (a, b)) in f_plain.iter().zip(f_diff.iter()).enumerate() {
            assert_eq!(a.1, b.1, "frame_diff altered decoded pixels on frame {i}");
        }
    }

    #[test]
    fn lossy_compression_shrinks_size_and_preserves_highlight() {
        let rec = make_test_recording(64, 64, 10, 15);
        for frame_diff in [false, true] {
            let mut base = GifOptimizeOptions::default_for_fps(15);
            base.colors = 64;
            base.frame_diff = frame_diff;
            base.lossy = 0;
            let bytes0 = encode_gif_optimized(&rec, &base).unwrap();

            let mut med = base;
            med.lossy = 60;
            let bytes60 = encode_gif_optimized(&rec, &med).unwrap();

            let mut high = base;
            high.lossy = 160;
            let bytes160 = encode_gif_optimized(&rec, &high).unwrap();

            assert!(
                bytes60.len() < bytes0.len(),
                "frame_diff={frame_diff}: lossy=60 ({}) should shrink below lossy=0 ({})",
                bytes60.len(),
                bytes0.len()
            );
            assert!(
                bytes160.len() <= bytes60.len(),
                "frame_diff={frame_diff}: lossy=160 ({}) should be <= lossy=60 ({})",
                bytes160.len(),
                bytes60.len()
            );

            let (_, _, decoded) = decode_gif_all_frames(&bytes160);
            for (_, rgba) in &decoded {
                let hl = (8 * 64 + 8) * 4;
                assert_eq!(&rgba[hl..hl + 4], &[0, 255, 0, 255]);
            }
        }
    }

    #[test]
    fn delay_and_loop_settings_are_written_into_gif_stream() {
        let rec = make_test_recording(16, 16, 3, 15);

        let mut opts_once = GifOptimizeOptions::default_for_fps(15);
        opts_once.delay_cs = 20; // 200 ms
        opts_once.loop_count = GifLoop::Times(1);
        let bytes_once = encode_gif_optimized(&rec, &opts_once).unwrap();
        let (_, _, decoded) = decode_gif_all_frames(&bytes_once);
        assert_eq!(decoded[0].0, 200);
        // Times(1) omits the NETSCAPE2.0 extension block
        assert!(
            !bytes_once.windows(11).any(|w| w == b"NETSCAPE2.0"),
            "Times(1) should omit NETSCAPE2.0 extension"
        );

        let mut opts_3 = opts_once;
        opts_3.loop_count = GifLoop::Times(3);
        let bytes_3 = encode_gif_optimized(&rec, &opts_3).unwrap();
        let pos = bytes_3
            .windows(11)
            .position(|w| w == b"NETSCAPE2.0")
            .expect("NETSCAPE2.0 extension present");
        // After "NETSCAPE2.0": sub-block len 3, sub-block id 1, u16 LE repeat count (3 - 1 = 2)
        assert_eq!(
            u16::from_le_bytes([bytes_3[pos + 13], bytes_3[pos + 14]]),
            2
        );

        let mut opts_inf = opts_once;
        opts_inf.loop_count = GifLoop::Forever;
        let bytes_inf = encode_gif_optimized(&rec, &opts_inf).unwrap();
        let pos_inf = bytes_inf
            .windows(11)
            .position(|w| w == b"NETSCAPE2.0")
            .expect("NETSCAPE2.0 extension present");
        assert_eq!(
            u16::from_le_bytes([bytes_inf[pos_inf + 13], bytes_inf[pos_inf + 14]]),
            0
        );
    }

    #[test]
    fn target_size_picker_fits_reachable_budget_and_reports_unreachable_budget() {
        let rec = make_test_recording(64, 64, 16, 15);
        let base = GifOptimizeOptions::default_for_fps(15);
        let orig = encode_gif_optimized(&rec, &base).unwrap();

        // Reachable target: 35% of original default size
        let target = (orig.len() * 35) / 100;
        let fitted = fit_gif_to_target_size(&rec, &base, target).unwrap();
        assert!(
            fitted.fits,
            "expected target {target} to fit (orig {}); summary: {}",
            orig.len(),
            fitted.summary
        );
        assert!(fitted.file_size <= target);
        assert_eq!(fitted.bytes.len(), fitted.file_size);
        assert!(!fitted.summary.is_empty());

        // Highlight must still be intact in the fitted GIF
        let (_, _, decoded) = decode_gif_all_frames(&fitted.bytes);
        let hl = (8 * 64 + 8) * 4;
        assert_eq!(&decoded[0].1[hl..hl + 4], &[0, 255, 0, 255]);

        // Unreachable tiny target (100 bytes)
        let impossible = fit_gif_to_target_size(&rec, &base, 100).unwrap();
        assert!(!impossible.fits);
        assert!(impossible.file_size < orig.len());
        assert!(impossible.summary.contains("Could not fit"));
    }

    /// Deterministic synthetic noisy photo-like animation (rich continuous grays +
    /// stationary Red spot highlight rectangle).
    fn make_noisy_photo_recording(
        width: u32,
        height: u32,
        frames: usize,
        fps: u16,
    ) -> RecordedGifFrames {
        let mut rec = RecordedGifFrames::new(width, height, fps).unwrap();
        let w = width as usize;
        let h = height as usize;
        for f in 0..frames {
            let mut rgba = vec![0u8; w * h * 4];
            let mut state: u32 = 0x9e37_79b9u32.wrapping_add((f as u32).wrapping_mul(0x85eb_ca6b));
            for y in 0..h {
                for x in 0..w {
                    let i = (y * w + x) * 4;
                    if (2..8).contains(&x) && (2..8).contains(&y) {
                        rgba[i] = 255;
                        rgba[i + 1] = 0;
                        rgba[i + 2] = 0;
                        rgba[i + 3] = 255;
                        continue;
                    }
                    // Smooth shaded sphere + animated wave + deterministic film grain
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let grain = ((state & 0x1f) as i32) - 16;
                    let dx = (x as f32 / w as f32) * 2.0 - 1.0;
                    let dy = (y as f32 / h as f32) * 2.0 - 1.0;
                    let r2 = dx * dx + dy * dy;
                    let base = if r2 < 0.7 {
                        let z = (0.7 - r2).sqrt();
                        let angle = (f as f32) * 0.35;
                        let dot = (dx * angle.cos() + dy * angle.sin() + z * 0.8).max(0.0);
                        (35.0 + dot * 185.0) as i32
                    } else {
                        ((x + y + f * 2) % 96) as i32 + 24
                    };
                    let g = (base + grain).clamp(0, 255) as u8;
                    rgba[i] = g;
                    rgba[i + 1] = g;
                    rgba[i + 2] = g;
                    rgba[i + 3] = 255;
                }
            }
            rec.push_frame(rgba).unwrap();
        }
        rec
    }

    /// Quantize a continuous recording in-place with Floyd dithering to `levels`
    /// gray levels (simulating a sketch that calls `dither(Floyd, levels)`).
    fn pre_dither_recording(src: &RecordedGifFrames, levels: u8) -> RecordedGifFrames {
        let mut out = RecordedGifFrames::new(src.width, src.height, src.fps).unwrap();
        for frame in &src.frames {
            let mut rgba = frame.clone();
            let mask: Vec<u8> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(|px| {
                    if px[0] == px[1] && px[1] == px[2] {
                        0
                    } else {
                        255
                    }
                })
                .collect();
            apply_with_mask_levels(
                &mut rgba,
                Some(&mask),
                src.width,
                src.height,
                DitherAlgorithm::Floyd,
                levels,
                (0, 0),
            );
            out.push_frame(rgba).unwrap();
        }
        out
    }

    /// Synthetic sparse-motion fixture (static background + tiny orbiting dot + Cyan highlight),
    /// matching the `feedback_trails` canvas-drift failure mode.
    fn make_sparse_motion_recording(
        width: u32,
        height: u32,
        frames: usize,
        fps: u16,
    ) -> RecordedGifFrames {
        let mut rec = RecordedGifFrames::new(width, height, fps).unwrap();
        let w = width as usize;
        let h = height as usize;
        for f in 0..frames {
            let mut rgba = vec![0u8; w * h * 4];
            let cx = (w / 2) as i32 + (((f as f32) * 0.5).cos() * 14.0) as i32;
            let cy = (h / 2) as i32 + (((f as f32) * 0.5).sin() * 10.0) as i32;
            for y in 0..h {
                for x in 0..w {
                    let i = (y * w + x) * 4;
                    let dx = x as i32 - cx;
                    let dy = y as i32 - cy;
                    let d2 = dx * dx + dy * dy;
                    if d2 <= 4 {
                        rgba[i] = 0;
                        rgba[i + 1] = 255;
                        rgba[i + 2] = 255;
                        rgba[i + 3] = 255;
                    } else if d2 <= 25 {
                        let g = (240 - d2 * 6).clamp(16, 240) as u8;
                        rgba[i] = g;
                        rgba[i + 1] = g;
                        rgba[i + 2] = g;
                        rgba[i + 3] = 255;
                    } else {
                        // Subtle static multi-level background
                        let g = 12 + (((x / 8 + y / 8) % 3) as u8) * 2;
                        rgba[i] = g;
                        rgba[i + 1] = g;
                        rgba[i + 2] = g;
                        rgba[i + 3] = 255;
                    }
                }
            }
            rec.push_frame(rgba).unwrap();
        }
        rec
    }

    fn gray_and_highlight_error(
        base: &[(u16, Vec<u8>)],
        cand: &[(u16, Vec<u8>)],
    ) -> (f64, u8, usize) {
        assert_eq!(base.len(), cand.len());
        let mut sum = 0u64;
        let mut count = 0u64;
        let mut max_e = 0u8;
        let mut hl_e = 0usize;
        for ((_, bf), (_, cf)) in base.iter().zip(cand.iter()) {
            for (bp, cp) in bf
                .as_chunks::<4>()
                .0
                .iter()
                .zip(cf.as_chunks::<4>().0.iter())
            {
                if bp[0] == bp[1] && bp[1] == bp[2] {
                    let e = bp[0].abs_diff(cp[0]);
                    sum += u64::from(e);
                    max_e = max_e.max(e);
                    count += 1;
                } else if bp[0..3] != cp[0..3] {
                    hl_e += 1;
                }
            }
        }
        let mean = if count > 0 {
            sum as f64 / count as f64
        } else {
            0.0
        };
        (mean, max_e, hl_e)
    }

    #[test]
    fn lossy_monotonic_and_never_inflates_across_fixtures_and_frame_diff() {
        let continuous_grad = make_test_recording(64, 64, 12, 15);
        let photo = make_noisy_photo_recording(64, 64, 10, 15);
        let dither4 = pre_dither_recording(&photo, 4);
        let dither2 = pre_dither_recording(&photo, 2);
        let sparse = make_sparse_motion_recording(64, 64, 10, 15);

        let cases: &[(&str, &RecordedGifFrames, u8, GifDither, u8)] = &[
            ("gradient_128", &continuous_grad, 128, GifDither::None, 1),
            (
                "gradient_30_floyd",
                &continuous_grad,
                30,
                GifDither::Floyd,
                2,
            ),
            ("photo_30_floyd", &photo, 30, GifDither::Floyd, 2),
            ("dither4_128", &dither4, 128, GifDither::None, 1),
            ("dither2_128", &dither2, 128, GifDither::None, 1),
            ("sparse_128", &sparse, 128, GifDither::None, 1),
        ];
        let sweep = [0u8, 1, 5, 10, 25, 50, 100, 150, 200];

        for &(label, rec, colors, dither, frame_skip) in cases {
            for frame_diff in [false, true] {
                let mut opts0 = GifOptimizeOptions::default_for_fps(rec.fps);
                opts0.colors = colors;
                opts0.dither = dither;
                opts0.frame_skip = frame_skip;
                opts0.frame_diff = frame_diff;
                opts0.lossy = 0;

                let bytes0 = encode_gif_optimized(rec, &opts0).unwrap();
                let (_, _, dec0) = decode_gif_all_frames(&bytes0);
                let mut prev_len = bytes0.len();

                for &lossy in &sweep[1..] {
                    let mut opts = opts0;
                    opts.lossy = lossy;
                    let bytes = encode_gif_optimized(rec, &opts).unwrap();
                    assert!(
                        bytes.len() <= prev_len && bytes.len() <= bytes0.len(),
                        "{label} (diff={frame_diff}) lossy={lossy}: size {} exceeded prev {prev_len} or lossy=0 {}",
                        bytes.len(),
                        bytes0.len()
                    );
                    let (_, _, dec) = decode_gif_all_frames(&bytes);
                    let (_, _, hl_err) = gray_and_highlight_error(&dec0, &dec);
                    assert_eq!(
                        hl_err, 0,
                        "{label} (diff={frame_diff}) lossy={lossy}: altered {hl_err} highlight pixels"
                    );
                    prev_len = bytes.len();
                }
            }
        }
    }

    #[test]
    fn lossy_eliminates_palette_dead_zones_and_saves_on_user_settings() {
        let photo = make_noisy_photo_recording(64, 64, 12, 15);

        // Palette-aware tolerance: no dead zone at lossy=10 for 30, 16, or 8 colors.
        for colors in [30u8, 16, 8] {
            let mut opts0 = GifOptimizeOptions::default_for_fps(15);
            opts0.colors = colors;
            opts0.dither = GifDither::Floyd;
            opts0.frame_skip = 2;
            opts0.frame_diff = false;
            opts0.lossy = 0;
            let bytes0 = encode_gif_optimized(&photo, &opts0).unwrap();

            let mut opts10 = opts0;
            opts10.lossy = 10;
            let bytes10 = encode_gif_optimized(&photo, &opts10).unwrap();
            assert!(
                bytes10.len() < bytes0.len(),
                "colors={colors}: lossy=10 ({}) should shrink below lossy=0 ({})",
                bytes10.len(),
                bytes0.len()
            );
        }

        // User's exact settings: 30 colors, Floyd, frame skip 2, scale 1, diff off.
        let mut user0 = GifOptimizeOptions::default_for_fps(15);
        user0.colors = 30;
        user0.dither = GifDither::Floyd;
        user0.frame_skip = 2;
        user0.scale = 1;
        user0.frame_diff = false;
        user0.lossy = 0;
        let bytes0 = encode_gif_optimized(&photo, &user0).unwrap();
        let (_, _, dec0) = decode_gif_all_frames(&bytes0);

        let mut user100 = user0;
        user100.lossy = 100;
        let bytes100 = encode_gif_optimized(&photo, &user100).unwrap();
        let saving_pct = (1.0 - bytes100.len() as f64 / bytes0.len() as f64) * 100.0;
        assert!(
            saving_pct >= 20.0,
            "expected >= 20% saving at lossy=100 on dithered photo, got {saving_pct:.1}% ({} -> {})",
            bytes0.len(),
            bytes100.len()
        );

        let mut user200 = user0;
        user200.lossy = 200;
        let bytes200 = encode_gif_optimized(&photo, &user200).unwrap();
        assert!(bytes200.len() <= bytes100.len());
        let (_, _, dec200) = decode_gif_all_frames(&bytes200);
        let (_, max_err_200, hl_err_200) = gray_and_highlight_error(&dec0, &dec200);
        assert_eq!(hl_err_200, 0);
        assert!(
            max_err_200 <= MAX_TONAL_PX_ERR as u8,
            "max tonal error at lossy=200 ({max_err_200}) exceeded bound {}",
            MAX_TONAL_PX_ERR as u8
        );
    }

    #[test]
    fn lossy_despeckle_compresses_2_and_4_level_dither_while_sparing_solid_shapes() {
        let photo = make_noisy_photo_recording(64, 64, 8, 15);
        let dither4 = pre_dither_recording(&photo, 4);
        let dither2 = pre_dither_recording(&photo, 2);

        // 4-level dithered source: lossy=100 shrinks and stays within 1 palette step (<= 85).
        let mut opts4 = GifOptimizeOptions::default_for_fps(15);
        opts4.colors = 4;
        opts4.lossy = 0;
        let b4_0 = encode_gif_optimized(&dither4, &opts4).unwrap();
        let (_, _, dec4_0) = decode_gif_all_frames(&b4_0);
        opts4.lossy = 100;
        let b4_100 = encode_gif_optimized(&dither4, &opts4).unwrap();
        let (_, _, dec4_100) = decode_gif_all_frames(&b4_100);
        assert!(
            b4_100.len() < b4_0.len(),
            "4-level dither lossy=100 ({}) should shrink below lossy=0 ({})",
            b4_100.len(),
            b4_0.len()
        );
        let (_, max_e4, hl_e4) = gray_and_highlight_error(&dec4_0, &dec4_100);
        assert_eq!(hl_e4, 0);
        assert!(max_e4 <= 85, "4-level despeckle max_err {max_e4} > 85");

        // 2-level dithered source: lossy=200 shrinks via isolated-pixel despeckling.
        let mut opts2 = GifOptimizeOptions::default_for_fps(15);
        opts2.colors = 2;
        opts2.lossy = 0;
        let b2_0 = encode_gif_optimized(&dither2, &opts2).unwrap();
        let (_, _, dec2_0) = decode_gif_all_frames(&b2_0);
        opts2.lossy = 200;
        let b2_200 = encode_gif_optimized(&dither2, &opts2).unwrap();
        let (_, _, dec2_200) = decode_gif_all_frames(&b2_200);
        assert!(
            b2_200.len() < b2_0.len(),
            "2-level dither lossy=200 ({}) should shrink below lossy=0 ({})",
            b2_200.len(),
            b2_0.len()
        );
        let (_, _, hl_e2) = gray_and_highlight_error(&dec2_0, &dec2_200);
        assert_eq!(hl_e2, 0);

        // Solid 2-level geometric rectangles (no isolated 1px dither speckles): pixels untouched.
        let mut solid = RecordedGifFrames::new(32, 32, 15).unwrap();
        for f in 0..4 {
            let mut rgba = vec![241u8; 32 * 32 * 4];
            for px in rgba.as_chunks_mut::<4>().0 {
                px[3] = 255;
            }
            for y in (6 + f)..(18 + f) {
                for x in (6 + f)..(18 + f) {
                    let i = (y * 32 + x) * 4;
                    rgba[i] = 0;
                    rgba[i + 1] = 0;
                    rgba[i + 2] = 0;
                }
            }
            solid.push_frame(rgba).unwrap();
        }
        let mut s_opts = GifOptimizeOptions::default_for_fps(15);
        s_opts.colors = 2;
        let bs0 = encode_gif_optimized(&solid, &s_opts).unwrap();
        let (_, _, ds0) = decode_gif_all_frames(&bs0);
        s_opts.lossy = 200;
        let bs200 = encode_gif_optimized(&solid, &s_opts).unwrap();
        let (_, _, ds200) = decode_gif_all_frames(&bs200);
        let (mean_s, max_s, _) = gray_and_highlight_error(&ds0, &ds200);
        assert_eq!(
            max_s, 0,
            "solid 2-level shapes should not be eroded (mean={mean_s})"
        );
    }

    #[test]
    fn lossy_scale_with_frame_diff_is_monotonic_and_preserves_highlight_blocks() {
        let rec = make_test_recording(32, 32, 8, 15);
        let mut base = GifOptimizeOptions::default_for_fps(15);
        base.colors = 30;
        base.dither = GifDither::Floyd;
        base.scale = 2;
        base.frame_diff = true;
        base.lossy = 0;
        let bytes0 = encode_gif_optimized(&rec, &base).unwrap();
        let mut prev = bytes0.len();

        for lossy in [10u8, 50, 100, 200] {
            let mut opts = base;
            opts.lossy = lossy;
            let bytes = encode_gif_optimized(&rec, &opts).unwrap();
            assert!(
                bytes.len() <= prev && bytes.len() <= bytes0.len(),
                "scale=2 diff=true lossy={lossy}: {} exceeded prev {prev} or lossy=0 {}",
                bytes.len(),
                bytes0.len()
            );
            let (w, h, decoded) = decode_gif_all_frames(&bytes);
            assert_eq!((w, h), (64, 64));
            for (_, rgba) in &decoded {
                // Highlight at source (6, 6) -> exact 2x2 green block at (12..14, 12..14)
                for sy in 0..2 {
                    for sx in 0..2 {
                        let i = ((12 + sy) * 64 + (12 + sx)) * 4;
                        assert_eq!(&rgba[i..i + 4], &[0, 255, 0, 255]);
                    }
                }
            }
            prev = bytes.len();
        }
    }

    #[test]
    fn fit_gif_to_target_size_is_deterministic_and_uses_active_lossy_candidates() {
        let photo = make_noisy_photo_recording(64, 64, 12, 15);
        let mut base = GifOptimizeOptions::default_for_fps(15);
        base.colors = 30;
        base.dither = GifDither::Floyd;
        let orig = encode_gif_optimized(&photo, &base).unwrap();

        // Tight target where lossless alone cannot fit so active lossy stages engage.
        let target = (orig.len() * 30) / 100;
        let fit1 = fit_gif_to_target_size(&photo, &base, target).unwrap();
        let fit2 = fit_gif_to_target_size(&photo, &base, target).unwrap();
        assert_eq!(fit1, fit2, "fit_gif_to_target_size must be deterministic");
        assert!(
            fit1.fits,
            "expected tight target {target} to fit: {}",
            fit1.summary
        );
        assert!(fit1.file_size <= target);
        assert!(
            fit1.options.lossy > 0,
            "expected an active lossy candidate, got {:?}",
            fit1.options
        );

        // Verify the chosen lossy setting actually shrinks vs lossy=0 with the same other options.
        let mut same_lossless = fit1.options;
        same_lossless.lossy = 0;
        let without_lossy = encode_gif_optimized(&photo, &same_lossless).unwrap();
        assert!(
            fit1.file_size < without_lossy.len(),
            "chosen lossy candidate ({}) should strictly shrink vs lossy=0 ({})",
            fit1.file_size,
            without_lossy.len()
        );
    }
}
