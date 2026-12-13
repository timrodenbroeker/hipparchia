//! Pure-Rust CPU software rasterizer matching the WebGPU [`Renderer`](super::Renderer)
//! pipeline (fills -> textured images -> strokes, top-left fill rule, 8-bit
//! subpixel precision, nearest-neighbor image sampling with alpha blending).
//!
//! Used as an automatic fallback when WebGPU is unavailable (for example in
//! browsers without `navigator.gpu` or headless environments) and verified
//! against native WebGPU output in unit tests.

use super::pipeline::{FrameCommands, RenderStep, Vertex};
use crate::image::{Image, ResolvedImageDraw};

const SUBPIXEL_SCALE: f32 = 256.0;
const SUBPIXEL_HALF: i64 = 128;
const COORD_CLAMP: f32 = 16_384.0;

#[inline]
fn float_to_unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

#[inline]
fn color_to_rgba8(c: [f32; 4]) -> [u8; 4] {
    [
        float_to_unorm8(c[0]),
        float_to_unorm8(c[1]),
        float_to_unorm8(c[2]),
        float_to_unorm8(c[3]),
    ]
}

#[inline]
fn to_fixed(v: f32) -> i64 {
    (v.clamp(-COORD_CLAMP, COORD_CLAMP) * SUBPIXEL_SCALE).round() as i64
}

#[inline]
fn edge_fn(ax: i64, ay: i64, bx: i64, by: i64, px: i64, py: i64) -> i64 {
    (bx - ax) * (py - ay) - (by - ay) * (px - ax)
}

#[inline]
fn top_left_bias(ax: i64, ay: i64, bx: i64, by: i64) -> i64 {
    if by < ay || (by == ay && bx > ax) {
        0
    } else {
        -1
    }
}

fn rasterize_solid_triangles(
    buf: &mut [u8],
    mask: &mut [u8],
    tags: &mut [u8],
    width: u32,
    height: u32,
    verts: &[Vertex],
) {
    let w_i64 = width as i64;
    let h_i64 = height as i64;
    let w_usize = width as usize;

    for tri in verts.as_chunks::<3>().0 {
        let v0 = tri[0];
        let mut v1 = tri[1];
        let mut v2 = tri[2];

        if !(v0.pos[0].is_finite()
            && v0.pos[1].is_finite()
            && v1.pos[0].is_finite()
            && v1.pos[1].is_finite()
            && v2.pos[0].is_finite()
            && v2.pos[1].is_finite())
        {
            continue;
        }

        let x0 = to_fixed(v0.pos[0]);
        let y0 = to_fixed(v0.pos[1]);
        let mut x1 = to_fixed(v1.pos[0]);
        let mut y1 = to_fixed(v1.pos[1]);
        let mut x2 = to_fixed(v2.pos[0]);
        let mut y2 = to_fixed(v2.pos[1]);

        let mut area = edge_fn(x0, y0, x1, y1, x2, y2);
        if area == 0 {
            continue;
        }
        if area < 0 {
            std::mem::swap(&mut x1, &mut x2);
            std::mem::swap(&mut y1, &mut y2);
            std::mem::swap(&mut v1, &mut v2);
            area = -area;
        }

        let min_x = (x0.min(x1).min(x2) >> 8).clamp(0, w_i64);
        let max_x = ((x0.max(x1).max(x2) + 255) >> 8).clamp(0, w_i64);
        let min_y = (y0.min(y1).min(y2) >> 8).clamp(0, h_i64);
        let max_y = ((y0.max(y1).max(y2) + 255) >> 8).clamp(0, h_i64);
        if min_x >= max_x || min_y >= max_y {
            continue;
        }

        let bias0 = top_left_bias(x1, y1, x2, y2);
        let bias1 = top_left_bias(x2, y2, x0, y0);
        let bias2 = top_left_bias(x0, y0, x1, y1);

        let flat = v0.color == v1.color && v1.color == v2.color;
        let flat_rgba = color_to_rgba8(v0.color);
        let flat_hl = v0.highlight == v1.highlight && v1.highlight == v2.highlight;
        let flat_mask = float_to_unorm8(v0.highlight);
        let flat_tag = v0.dither_tag as u8;
        let inv_area = 1.0 / (area as f64);

        for py in min_y..max_y {
            let cy = (py << 8) + SUBPIXEL_HALF;
            let row_off = (py as usize) * w_usize;
            for px in min_x..max_x {
                let cx = (px << 8) + SUBPIXEL_HALF;
                let e0 = edge_fn(x1, y1, x2, y2, cx, cy);
                let e1 = edge_fn(x2, y2, x0, y0, cx, cy);
                let e2 = edge_fn(x0, y0, x1, y1, cx, cy);
                if ((e0 + bias0) | (e1 + bias1) | (e2 + bias2)) >= 0 {
                    let pix_idx = row_off + px as usize;
                    let dst = pix_idx * 4;
                    tags[pix_idx] = flat_tag;
                    if flat && flat_hl {
                        buf[dst..dst + 4].copy_from_slice(&flat_rgba);
                        mask[pix_idx] = flat_mask;
                    } else {
                        let w0 = (e0 as f64) * inv_area;
                        let w1 = (e1 as f64) * inv_area;
                        let w2 = (e2 as f64) * inv_area;
                        if flat {
                            buf[dst..dst + 4].copy_from_slice(&flat_rgba);
                        } else {
                            let c = [
                                (w0 * v0.color[0] as f64
                                    + w1 * v1.color[0] as f64
                                    + w2 * v2.color[0] as f64)
                                    as f32,
                                (w0 * v0.color[1] as f64
                                    + w1 * v1.color[1] as f64
                                    + w2 * v2.color[1] as f64)
                                    as f32,
                                (w0 * v0.color[2] as f64
                                    + w1 * v1.color[2] as f64
                                    + w2 * v2.color[2] as f64)
                                    as f32,
                                (w0 * v0.color[3] as f64
                                    + w1 * v1.color[3] as f64
                                    + w2 * v2.color[3] as f64)
                                    as f32,
                            ];
                            buf[dst..dst + 4].copy_from_slice(&color_to_rgba8(c));
                        }
                        mask[pix_idx] = if flat_hl {
                            flat_mask
                        } else {
                            let hl = (w0 * v0.highlight as f64
                                + w1 * v1.highlight as f64
                                + w2 * v2.highlight as f64)
                                as f32;
                            float_to_unorm8(hl)
                        };
                    }
                }
            }
        }
    }
}

fn sample_nearest(img: &Image, u: f64, v: f64) -> [f32; 4] {
    if img.width == 0 || img.height == 0 || img.rgba.len() < (img.width * img.height * 4) as usize {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let w = img.width as i32;
    let h = img.height as i32;
    let x = (u.clamp(0.0, 1.0) * (w as f64)).floor() as i32;
    let y = (v.clamp(0.0, 1.0) * (h as f64)).floor() as i32;
    let x = x.clamp(0, w - 1) as usize;
    let y = y.clamp(0, h - 1) as usize;
    let i = (y * img.width as usize + x) * 4;
    [
        img.rgba[i] as f32 / 255.0,
        img.rgba[i + 1] as f32 / 255.0,
        img.rgba[i + 2] as f32 / 255.0,
        img.rgba[i + 3] as f32 / 255.0,
    ]
}

#[allow(clippy::too_many_arguments)]
fn rasterize_image_triangle(
    buf: &mut [u8],
    mask: &mut [u8],
    tags: &mut [u8],
    size: (u32, u32),
    pts: [[f32; 2]; 3],
    uvs: [[f64; 2]; 3],
    img: &Image,
    dither_tag: u8,
) {
    let (width, height) = size;
    let p0 = pts[0];
    let mut p1 = pts[1];
    let mut p2 = pts[2];
    let uv0 = uvs[0];
    let mut uv1 = uvs[1];
    let mut uv2 = uvs[2];

    if !(p0[0].is_finite()
        && p0[1].is_finite()
        && p1[0].is_finite()
        && p1[1].is_finite()
        && p2[0].is_finite()
        && p2[1].is_finite())
    {
        return;
    }

    let x0 = to_fixed(p0[0]);
    let y0 = to_fixed(p0[1]);
    let mut x1 = to_fixed(p1[0]);
    let mut y1 = to_fixed(p1[1]);
    let mut x2 = to_fixed(p2[0]);
    let mut y2 = to_fixed(p2[1]);

    let mut area = edge_fn(x0, y0, x1, y1, x2, y2);
    if area == 0 {
        return;
    }
    if area < 0 {
        std::mem::swap(&mut x1, &mut x2);
        std::mem::swap(&mut y1, &mut y2);
        std::mem::swap(&mut p1, &mut p2);
        std::mem::swap(&mut uv1, &mut uv2);
        area = -area;
    }
    let _ = (&p1, &p2);

    let w_i64 = width as i64;
    let h_i64 = height as i64;
    let w_usize = width as usize;

    let min_x = (x0.min(x1).min(x2) >> 8).clamp(0, w_i64);
    let max_x = ((x0.max(x1).max(x2) + 255) >> 8).clamp(0, w_i64);
    let min_y = (y0.min(y1).min(y2) >> 8).clamp(0, h_i64);
    let max_y = ((y0.max(y1).max(y2) + 255) >> 8).clamp(0, h_i64);
    if min_x >= max_x || min_y >= max_y {
        return;
    }

    let bias0 = top_left_bias(x1, y1, x2, y2);
    let bias1 = top_left_bias(x2, y2, x0, y0);
    let bias2 = top_left_bias(x0, y0, x1, y1);
    let inv_area = 1.0 / (area as f64);

    for py in min_y..max_y {
        let cy = (py << 8) + SUBPIXEL_HALF;
        let row_off = (py as usize) * w_usize;
        for px in min_x..max_x {
            let cx = (px << 8) + SUBPIXEL_HALF;
            let e0 = edge_fn(x1, y1, x2, y2, cx, cy);
            let e1 = edge_fn(x2, y2, x0, y0, cx, cy);
            let e2 = edge_fn(x0, y0, x1, y1, cx, cy);
            if ((e0 + bias0) | (e1 + bias1) | (e2 + bias2)) >= 0 {
                let w0 = (e0 as f64) * inv_area;
                let w1 = (e1 as f64) * inv_area;
                let w2 = (e2 as f64) * inv_area;
                let u = w0 * uv0[0] + w1 * uv1[0] + w2 * uv2[0];
                let v = w0 * uv0[1] + w1 * uv1[1] + w2 * uv2[1];
                let src = sample_nearest(img, u, v);
                let sa = src[3];
                let pix_idx = row_off + px as usize;
                let dst = pix_idx * 4;
                if sa >= 1.0 {
                    buf[dst..dst + 4].copy_from_slice(&color_to_rgba8(src));
                    mask[pix_idx] = 0;
                    tags[pix_idx] = dither_tag;
                } else if sa > 0.0 {
                    let inv_sa = 1.0 - sa;
                    let dr = buf[dst] as f32 / 255.0;
                    let dg = buf[dst + 1] as f32 / 255.0;
                    let db = buf[dst + 2] as f32 / 255.0;
                    let da = buf[dst + 3] as f32 / 255.0;
                    let blended = [
                        src[0] * sa + dr * inv_sa,
                        src[1] * sa + dg * inv_sa,
                        src[2] * sa + db * inv_sa,
                        sa + da * inv_sa,
                    ];
                    buf[dst..dst + 4].copy_from_slice(&color_to_rgba8(blended));
                    let dm = mask[pix_idx] as f32 / 255.0;
                    mask[pix_idx] = float_to_unorm8(dm * inv_sa);
                    tags[pix_idx] = dither_tag;
                }
            }
        }
    }
}

fn fill_clear(buf: &mut [u8], mask: &mut [u8], tags: &mut [u8], clear: wgpu::Color) {
    let clear_rgba = [
        float_to_unorm8(clear.r as f32),
        float_to_unorm8(clear.g as f32),
        float_to_unorm8(clear.b as f32),
        float_to_unorm8(clear.a as f32),
    ];
    for px in buf.as_chunks_mut::<4>().0 {
        *px = clear_rgba;
    }
    mask.fill(0);
    tags.fill(0);
}

#[allow(clippy::too_many_arguments)]
fn rasterize_geometry_batch(
    buf: &mut [u8],
    mask: &mut [u8],
    tags: &mut [u8],
    size: (u32, u32),
    fills: &[Vertex],
    strokes: &[Vertex],
    images: &[ResolvedImageDraw],
    image_assets: &[Image],
) {
    let (width, height) = size;
    rasterize_solid_triangles(buf, mask, tags, width, height, fills);

    for draw in images {
        let Some(img) = image_assets.get(draw.image) else {
            continue;
        };
        let c = draw.corners;
        rasterize_image_triangle(
            buf,
            mask,
            tags,
            (width, height),
            [c[0], c[1], c[2]],
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
            img,
            draw.dither_tag,
        );
        rasterize_image_triangle(
            buf,
            mask,
            tags,
            (width, height),
            [c[0], c[2], c[3]],
            [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            img,
            draw.dither_tag,
        );
    }

    rasterize_solid_triangles(buf, mask, tags, width, height, strokes);
}

/// Render an ordered [`FrameCommands`] on the CPU, including post-process
/// dithering (using the explicit highlight mask and per-pixel `dither_for()`
/// tags) if configured on `frame`.
/// Pixel shader steps cannot run in the CPU software fallback, so they leave
/// the canvas unchanged; the returned boolean is `true` if any shader step was
/// skipped.
pub fn render_frame_to_rgba_cpu(
    size: (u32, u32),
    frame: &FrameCommands,
    image_assets: &[Image],
) -> (Vec<u8>, bool) {
    let (width, height) = size;
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let mut buf = vec![0u8; pixel_count * 4];
    let mut mask = vec![0u8; pixel_count];
    let mut tags = vec![0u8; pixel_count];
    fill_clear(&mut buf, &mut mask, &mut tags, frame.clear);

    let mut skipped_shaders = false;
    for step in &frame.steps {
        match step {
            RenderStep::Clear(color) => fill_clear(&mut buf, &mut mask, &mut tags, *color),
            RenderStep::Geometry {
                fills,
                strokes,
                images,
            } => rasterize_geometry_batch(
                &mut buf,
                &mut mask,
                &mut tags,
                size,
                fills,
                strokes,
                images,
                image_assets,
            ),
            RenderStep::Shader(_)
            | RenderStep::Render(_)
            | RenderStep::Compute(_)
            | RenderStep::CanvasToTexture { .. }
            | RenderStep::TextureToCanvas { .. } => {
                skipped_shaders = true;
            }
            RenderStep::BufferWrite { .. } | RenderStep::ClearDepth => {}
        }
    }
    if frame.dither.is_some() || frame.has_dither_tags {
        crate::dither::apply_with_mask_tags_offset(
            &mut buf,
            Some(&mask),
            Some(&tags),
            width,
            height,
            frame.dither,
            frame.dither_offset,
        );
    }
    (buf, skipped_shaders)
}

/// Render one frame into a tightly packed RGBA8 buffer on the CPU, matching
/// [`super::render_to_rgba`] (clear -> fills -> images -> strokes).
pub fn render_to_rgba_cpu(
    size: (u32, u32),
    clear: wgpu::Color,
    fills: &[Vertex],
    strokes: &[Vertex],
    images: &[ResolvedImageDraw],
    image_assets: &[Image],
) -> Vec<u8> {
    let (width, height) = size;
    let pixel_count = (width as usize).saturating_mul(height as usize);
    let mut buf = vec![0u8; pixel_count * 4];
    let mut mask = vec![0u8; pixel_count];
    let mut tags = vec![0u8; pixel_count];
    fill_clear(&mut buf, &mut mask, &mut tags, clear);
    rasterize_geometry_batch(
        &mut buf,
        &mut mask,
        &mut tags,
        size,
        fills,
        strokes,
        images,
        image_assets,
    );
    buf
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::{render_frame_to_rgba, with_test_device, Renderer};
    use crate::{Context, DitherAlgorithm, HighlightColor};

    fn render_both(mut setup_and_draw: impl FnMut(&mut Context)) -> (Vec<u8>, Vec<u8>) {
        with_test_device(|device, queue| {
            let mut h = Context::new(128, 128);
            h.set_gpu(device.clone(), queue.clone());
            setup_and_draw(&mut h);
            h.apply_pending_size();
            let (cw, ch) = h.canvas();
            let frame = h.take_frame_commands();
            let mut renderer = Renderer::new(device, wgpu::TextureFormat::Rgba8Unorm);

            let gpu = render_frame_to_rgba(
                device,
                queue,
                &mut renderer,
                (cw, ch),
                &frame,
                h.images(),
                h.buffers(),
                h.textures(),
            )
            .expect("GPU render failed");
            let (cpu, _) = render_frame_to_rgba_cpu((cw, ch), &frame, h.images());
            (gpu, cpu)
        })
    }

    #[test]
    fn cpu_matches_gpu_for_rects_highlight_and_strokes() {
        let (gpu, cpu) = render_both(|h| {
            h.background(120);
            h.highlight(HighlightColor::Blue);
            h.stroke(0);
            h.stroke_weight(2.0);
            h.rect(24.0, 24.0, 80.0, 80.0);
            h.no_stroke();
            h.fill(0);
            h.rect(52.0, 52.0, 24.0, 24.0);
        });
        assert_eq!(
            gpu, cpu,
            "rects, highlight, and axis-aligned strokes must match byte-for-byte"
        );
    }

    #[test]
    fn cpu_matches_gpu_for_gradient_circle_and_dither() {
        let (gpu, cpu) = render_both(|h| {
            h.dither(DitherAlgorithm::Floyd, 3);
            h.no_stroke();
            for y in 0..h.height {
                let level = crate::map(y as f32, 0.0, h.height as f32, 0.0, 127.0) as u8;
                h.fill(level);
                h.rect(0.0, y as f32, h.width as f32, 1.0);
            }
            h.fill(127);
            h.circle(64.0, 64.0, 30.0);
        });
        let mismatches = gpu
            .as_chunks::<4>()
            .0
            .iter()
            .zip(cpu.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            mismatches, 0,
            "gradient + circle + Floyd dither mismatch count: {mismatches}"
        );
    }

    #[test]
    fn cpu_matches_gpu_for_rotated_spiral() {
        let (gpu, cpu) = render_both(|h| {
            let s = 128.0 / 900.0;
            h.background(120);
            h.no_stroke();
            h.fill(0);
            let tiles = 120;
            let step = 360.0 / tiles as f32;
            h.push();
            h.translate(64.0, 64.0);
            for i in 0..tiles {
                h.push();
                h.rotate((i as f32 * step * 7.0).to_radians());
                h.translate(i as f32 * 3.0 * s, 0.0);
                let w = 55.0 * s;
                h.rect(-w / 2.0, -w / 2.0, w, w);
                h.pop();
            }
            h.pop();
        });
        let total = 128 * 128;
        let mismatches = gpu
            .as_chunks::<4>()
            .0
            .iter()
            .zip(cpu.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        // Allow at most tiny subpixel tie-breaking differences on rotated edges,
        // while verifying near-identical output.
        assert!(
            mismatches <= total / 500,
            "rotated spiral had {mismatches} mismatched pixels out of {total}"
        );
    }

    #[test]
    fn cpu_matches_gpu_for_in_memory_image() {
        let mut png_bytes = Vec::new();
        {
            let mut img = ::image::RgbaImage::new(8, 8);
            for (x, y, p) in img.enumerate_pixels_mut() {
                let v = ((x + y) * 16) as u8;
                *p = ::image::Rgba([v, v.saturating_add(40), 255 - v, 255]);
            }
            let mut cursor = std::io::Cursor::new(&mut png_bytes);
            img.write_to(&mut cursor, ::image::ImageFormat::Png)
                .unwrap();
        }
        let (gpu, cpu) = render_both(|h| {
            h.register_image_bytes("mem/test.png", &png_bytes).unwrap();
            h.background(20);
            h.image("mem/test.png", 16.0, 16.0);
            h.image_size("mem/test.png", 48.0, 48.0, 32.0, 32.0);
        });
        let max_diff = gpu
            .iter()
            .zip(cpu.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 1,
            "in-memory image max channel delta was {max_diff} (expected <= 1)"
        );
    }

    #[test]
    fn image_drawn_at_2x_uses_nearest_filtering_with_hard_edges_on_gpu_and_cpu() {
        let mut png_bytes = Vec::new();
        {
            let mut img = ::image::RgbaImage::new(2, 2);
            img.put_pixel(0, 0, ::image::Rgba([0, 0, 0, 255]));
            img.put_pixel(1, 0, ::image::Rgba([255, 255, 255, 255]));
            img.put_pixel(0, 1, ::image::Rgba([255, 255, 255, 255]));
            img.put_pixel(1, 1, ::image::Rgba([0, 0, 0, 255]));
            let mut cursor = std::io::Cursor::new(&mut png_bytes);
            img.write_to(&mut cursor, ::image::ImageFormat::Png)
                .unwrap();
        }
        let (gpu, cpu) = render_both(|h| {
            h.size(4, 4);
            h.register_image_bytes("mem/check.png", &png_bytes).unwrap();
            h.background(64);
            h.image_size("mem/check.png", 0.0, 0.0, 4.0, 4.0);
        });

        assert_eq!(
            gpu, cpu,
            "GPU and CPU nearest-neighbor image scaling must match byte-for-byte"
        );

        let black = [0u8, 0, 0, 255];
        let white = [255u8, 255, 255, 255];
        for y in 0..4usize {
            for x in 0..4usize {
                let i = (y * 4 + x) * 4;
                let px = &gpu[i..i + 4];
                let expected = if (x < 2) == (y < 2) { &black } else { &white };
                assert_eq!(
                    px, expected,
                    "pixel ({x}, {y}) had unexpected/interpolated value {px:?} (expected {expected:?})"
                );
            }
        }
    }
}
