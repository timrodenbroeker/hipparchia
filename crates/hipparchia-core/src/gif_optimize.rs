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

/// Apply LZW-dictionary-guided lossy compression to a single indexed frame
/// buffer (optionally with an underlying `canvas_row_pixels` slice when
/// encoding a `frame_diff` sub-frame containing `transparent_idx`).
///
/// Updates `buf` in place (and writes the emitted opaque indices back into
/// `emitted_canvas` when provided so subsequent diff frames track the true
/// decoded canvas). Chromatic / highlight pixels are never altered.
#[allow(clippy::too_many_arguments)]
fn apply_lzw_lossy_buffer(
    buf: &mut [u8],
    desired_opaque: &[u8],
    underlying_canvas: Option<&mut [u8]>,
    width: usize,
    palette: &GlobalPalette,
    min_code_size: u8,
    lossy: u8,
    transparent_idx: Option<u8>,
) {
    if lossy == 0 || buf.is_empty() {
        return;
    }
    // Map lossy 1..=200 to gray error tolerance in 0..=255 units.
    // Smooth curve: gentle at low values (20 -> ~8), strong at high values (200 -> ~85).
    let tol = (f32::from(lossy) * 0.42).max(1.0);
    let mut lzw = ShadowLzw::new(min_code_size);
    let mut prefix: Option<u16> = None;
    let mut err = 0.0_f32;
    let mut canvas = underlying_canvas;

    for i in 0..buf.len() {
        if width > 0 && i % width == 0 {
            err = 0.0;
        }

        let desired_idx = desired_opaque[i];
        let is_hl = palette.is_chromatic[usize::from(desired_idx)];
        let default_sym = buf[i];

        let (chosen_sym, next_prefix) = if is_hl {
            // Never alter spot highlight / chromatic pixels.
            err = 0.0;
            let next = prefix.and_then(|p| lzw.find_exact(p, default_sym));
            (default_sym, next)
        } else {
            let desired_g = f32::from(palette.gray_value(desired_idx));
            let target = (desired_g + err).clamp(0.0, 255.0);

            if let Some(p) = prefix {
                // Fast check: if the exact default symbol continues an LZW match
                // with zero accumulated drift (or zero error), keep it immediately.
                if let Some(child) = lzw.find_exact(p, default_sym) {
                    let sym_g = if Some(default_sym) == transparent_idx {
                        canvas
                            .as_ref()
                            .map(|c| f32::from(palette.gray_value(c[i])))
                            .unwrap_or(desired_g)
                    } else {
                        f32::from(palette.gray_value(default_sym))
                    };
                    if (sym_g - target).abs() <= 1.0 {
                        (default_sym, Some(child))
                    } else {
                        // Also check if another dictionary continuation matches target even better.
                        let mut best: Option<(u8, u16, f32)> =
                            Some((default_sym, child, (sym_g - target).abs()));
                        let mut c_node = lzw.first_child[usize::from(p)];
                        while c_node != ShadowLzw::NONE {
                            let sym = lzw.edge_sym[usize::from(c_node)];
                            if sym != default_sym {
                                if Some(sym) == transparent_idx {
                                    if let Some(cv) = canvas.as_ref() {
                                        if !palette.is_chromatic[usize::from(cv[i])] {
                                            let d = (f32::from(palette.gray_value(cv[i])) - target)
                                                .abs();
                                            if d <= tol && best.is_none_or(|b| d < b.2) {
                                                best = Some((sym, c_node, d));
                                            }
                                        }
                                    }
                                } else if !palette.is_chromatic[usize::from(sym)] {
                                    let d = (f32::from(palette.gray_value(sym)) - target).abs();
                                    if d <= tol && best.is_none_or(|b| d < b.2) {
                                        best = Some((sym, c_node, d));
                                    }
                                }
                            }
                            c_node = lzw.next_sibling[usize::from(c_node)];
                        }
                        let (sym, child, _) = best.unwrap();
                        (sym, Some(child))
                    }
                } else {
                    // Exact symbol is NOT in the dictionary under `p`: look for any
                    // existing dictionary continuation within `tol` so we extend the
                    // current LZW phrase instead of emitting a new code!
                    let mut best: Option<(u8, u16, f32)> = None;
                    let mut c_node = lzw.first_child[usize::from(p)];
                    while c_node != ShadowLzw::NONE {
                        let sym = lzw.edge_sym[usize::from(c_node)];
                        if Some(sym) == transparent_idx {
                            if let Some(cv) = canvas.as_ref() {
                                if !palette.is_chromatic[usize::from(cv[i])] {
                                    let d = (f32::from(palette.gray_value(cv[i])) - target).abs();
                                    if d <= tol && best.is_none_or(|b| d < b.2) {
                                        best = Some((sym, c_node, d));
                                    }
                                }
                            }
                        } else if !palette.is_chromatic[usize::from(sym)] {
                            let d = (f32::from(palette.gray_value(sym)) - target).abs();
                            if d <= tol && best.is_none_or(|b| d < b.2) {
                                best = Some((sym, c_node, d));
                            }
                        }
                        c_node = lzw.next_sibling[usize::from(c_node)];
                    }

                    if let Some((sym, child, _)) = best {
                        (sym, Some(child))
                    } else {
                        // Also allow continuing an immediate horizontal run (which builds
                        // long repeated-symbol LZW chains) when within tolerance.
                        let mut fallback = default_sym;
                        if i > 0 && (width == 0 || i % width != 0) {
                            let prev_sym = buf[i - 1];
                            if Some(prev_sym) == transparent_idx {
                                if let Some(cv) = canvas.as_ref() {
                                    if !palette.is_chromatic[usize::from(cv[i])] {
                                        let d =
                                            (f32::from(palette.gray_value(cv[i])) - target).abs();
                                        if d <= tol * 0.65 {
                                            fallback = prev_sym;
                                        }
                                    }
                                }
                            } else if !palette.is_chromatic[usize::from(prev_sym)] {
                                let d = (f32::from(palette.gray_value(prev_sym)) - target).abs();
                                if d <= tol * 0.65 {
                                    fallback = prev_sym;
                                }
                            }
                        }
                        let next = lzw.find_exact(p, fallback);
                        (fallback, next)
                    }
                }
            } else {
                (default_sym, None)
            }
        };

        buf[i] = chosen_sym;

        // Track emitted color & propagate damped error for gray pixels.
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
            let desired_g = f32::from(palette.gray_value(desired_idx));
            let target = (desired_g + err).clamp(0.0, 255.0);
            err = ((target - emitted_g) * 0.5).clamp(-tol, tol);
        } else if Some(chosen_sym) != transparent_idx {
            if let Some(cv) = canvas.as_deref_mut() {
                cv[i] = chosen_sym;
            }
        }

        // Advance shadow LZW state.
        match (prefix, next_prefix) {
            (None, _) => {
                prefix = Some(u16::from(chosen_sym));
            }
            (Some(_), Some(child)) => {
                prefix = Some(child);
            }
            (Some(p), None) => {
                lzw.insert(p, chosen_sym);
                prefix = Some(u16::from(chosen_sym));
            }
        }
    }
}

/// Apply temporal hysteresis on indexed frames before diff bounding-box
/// computation so nearly-unchanged gray pixels stay identical to `prev_canvas`
/// (shrinking dirty bounding boxes and creating long transparent runs).
fn apply_lossy_temporal_hysteresis(
    cur: &mut [u8],
    prev_canvas: &[u8],
    palette: &GlobalPalette,
    lossy: u8,
) {
    if lossy == 0 {
        return;
    }
    let tol = f32::from(lossy) * 0.35;
    for (c_px, &p_px) in cur.iter_mut().zip(prev_canvas.iter()) {
        if *c_px == p_px
            || palette.is_chromatic[usize::from(*c_px)]
            || palette.is_chromatic[usize::from(p_px)]
        {
            continue;
        }
        let d = (f32::from(palette.gray_value(*c_px)) - f32::from(palette.gray_value(p_px))).abs();
        if d <= tol {
            *c_px = p_px;
        }
    }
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

    // When `frame_diff` is off (or when scaling > 1), run shadow-LZW lossy
    // compression at native resolution so scaled pixels remain crisp NxN blocks.
    if opts.lossy > 0 && (!opts.frame_diff || opts.scale > 1) {
        let mut prev_canvas: Option<Vec<u8>> = None;
        for frame in &mut indexed_frames {
            if opts.frame_diff {
                if let Some(prev) = &prev_canvas {
                    apply_lossy_temporal_hysteresis(frame, prev, &palette, opts.lossy);
                }
            }
            let desired = frame.clone();
            apply_lzw_lossy_buffer(
                frame,
                &desired,
                None,
                w as usize,
                &palette,
                min_code_size,
                opts.lossy,
                None,
            );
            prev_canvas = Some(frame.clone());
        }
    }

    // Scale indexed pixels after native-res quantization/lossy so pixels stay sharp blocks.
    let mut scaled_frames: Vec<Vec<u8>> = if opts.scale > 1 {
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

    if !opts.frame_diff {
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
    } else {
        let transparent_idx = palette
            .transparent_idx
            .expect("transparent index reserved when frame_diff is enabled");
        let ow = out_w as usize;
        let oh = out_h as usize;
        let lossy_on_subframe = opts.lossy > 0 && opts.scale == 1;

        // Frame 0: full canvas, DisposalMethod::Keep so subsequent diff frames compose onto it.
        if lossy_on_subframe {
            let desired0 = scaled_frames[0].clone();
            apply_lzw_lossy_buffer(
                &mut scaled_frames[0],
                &desired0,
                None,
                ow,
                &palette,
                min_code_size,
                opts.lossy,
                None,
            );
        }
        let mut canvas = scaled_frames[0].clone();
        {
            let frame0 = gif::Frame {
                width: out_w as u16,
                height: out_h as u16,
                delay: opts.delay_cs,
                dispose: gif::DisposalMethod::Keep,
                buffer: Cow::Borrowed(&canvas),
                palette: None,
                transparent: None,
                ..Default::default()
            };
            encoder
                .write_frame(&frame0)
                .map_err(|e| format!("write_frame failed: {e}"))?;
        }

        // Subsequent frames: crop to tight changed bounding box and mark unchanged pixels transparent.
        for cur in scaled_frames.iter_mut().skip(1) {
            if lossy_on_subframe {
                apply_lossy_temporal_hysteresis(cur, &canvas, &palette, opts.lossy);
            }

            let mut min_x = ow;
            let mut min_y = oh;
            let mut max_x = 0usize;
            let mut max_y = 0usize;
            let mut any_changed = false;

            for y in 0..oh {
                let row = y * ow;
                for x in 0..ow {
                    let i = row + x;
                    if cur[i] != canvas[i] {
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
                let patch = [transparent_idx];
                let frame = gif::Frame {
                    left: 0,
                    top: 0,
                    width: 1,
                    height: 1,
                    delay: opts.delay_cs,
                    dispose: gif::DisposalMethod::Keep,
                    transparent: Some(transparent_idx),
                    palette: None,
                    buffer: Cow::Borrowed(&patch),
                    ..Default::default()
                };
                encoder
                    .write_frame(&frame)
                    .map_err(|e| format!("write_frame failed: {e}"))?;
                continue;
            }

            let sub_w = max_x - min_x + 1;
            let sub_h = max_y - min_y + 1;
            let mut sub_buf = vec![transparent_idx; sub_w * sub_h];

            if lossy_on_subframe {
                let mut desired_sub = vec![0u8; sub_w * sub_h];
                let mut canvas_sub = vec![0u8; sub_w * sub_h];
                for sy in 0..sub_h {
                    let src_row = (min_y + sy) * ow + min_x;
                    let dst_row = sy * sub_w;
                    for sx in 0..sub_w {
                        let si = src_row + sx;
                        let di = dst_row + sx;
                        let v = cur[si];
                        desired_sub[di] = v;
                        canvas_sub[di] = canvas[si];
                        if v != canvas[si] {
                            sub_buf[di] = v;
                        }
                    }
                }
                apply_lzw_lossy_buffer(
                    &mut sub_buf,
                    &desired_sub,
                    Some(&mut canvas_sub),
                    sub_w,
                    &palette,
                    min_code_size,
                    opts.lossy,
                    Some(transparent_idx),
                );
                // Commit true decoded canvas pixels back to `canvas`.
                for sy in 0..sub_h {
                    let src_row = (min_y + sy) * ow + min_x;
                    let dst_row = sy * sub_w;
                    canvas[src_row..src_row + sub_w]
                        .copy_from_slice(&canvas_sub[dst_row..dst_row + sub_w]);
                }
            } else {
                for sy in 0..sub_h {
                    let src_row = (min_y + sy) * ow + min_x;
                    let dst_row = sy * sub_w;
                    for sx in 0..sub_w {
                        let si = src_row + sx;
                        let v = cur[si];
                        if v != canvas[si] {
                            sub_buf[dst_row + sx] = v;
                            canvas[si] = v;
                        }
                    }
                }
            }

            let frame = gif::Frame {
                left: min_x as u16,
                top: min_y as u16,
                width: sub_w as u16,
                height: sub_h as u16,
                delay: opts.delay_cs,
                dispose: gif::DisposalMethod::Keep,
                transparent: Some(transparent_idx),
                palette: None,
                buffer: Cow::Owned(sub_buf),
                ..Default::default()
            };
            encoder
                .write_frame(&frame)
                .map_err(|e| format!("write_frame failed: {e}"))?;
        }
    }

    encoder
        .into_inner()
        .map_err(|e| format!("cannot finalize GIF: {e}"))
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

    // Stage 3: moderate lossy + fewer gray levels (still keeping all frames).
    for &(c, lossy) in &[(16u8, 25u8), (16, 50), (8, 80), (4, 100)] {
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
                (base.colors.min(16), base.lossy.max(30)),
                (base.colors.min(8), base.lossy.max(60)),
                (base.colors.min(4), base.lossy.max(100)),
            ] {
                let mut opt = skipped_base;
                opt.colors = c;
                opt.lossy = lossy;
                push_candidate(opt);
            }
        }
    }

    // Stage 5: aggressive fallback (2 colors + high lossy at max skip).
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
}
