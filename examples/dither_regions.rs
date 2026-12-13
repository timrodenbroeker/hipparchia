//! Sketch: mixing per-draw dithering regions in one animated composition:
//! global Floyd-Steinberg backdrop (`dither_for_reset`), a rotating 4x4 Bayer
//! band (`dither_for`), an orbiting 128x128 BlueNoise shaded sphere, and an
//! undithered full-128-gray bar (`no_dither_for`).
//! Run with: cargo run --example dither_regions

use hipparchia::prelude::*;

#[derive(Default)]
struct DitherRegions;

impl Sketch for DitherRegions {
    fn setup(&mut self) {
        size(128, 128);
        zoom(4.0);
        dither(DitherAlgorithm::Floyd, 3);
        dur(60);
        save_gif(20, 60, GifMode::EveryFrame);
    }

    fn draw(&mut self) {
        let w = width();
        let h = height();
        let angle = (frame_count() as f32 - 1.0) / 60.0 * 360.0;
        no_stroke();

        // 1. Untagged vertical gradient backdrop -> uses global Floyd(3)
        dither_for_reset();
        for y in 0..h {
            let level = map(y as f32, 0.0, h as f32, 14.0, 112.0) as u8;
            fill(level);
            rect(0.0, y as f32, w as f32, 1.0);
        }

        // 2. Bold 2-color Bayer diagonal panel
        dither_for(DitherAlgorithm::Bayer, 2);
        push();
        translate(64.0, 64.0);
        rotate((angle * 0.5).to_radians());
        for i in 0..24 {
            let x = -48.0 + i as f32 * 4.0;
            fill(map(i as f32, 0.0, 23.0, 20.0, 118.0) as u8);
            rect(x, -16.0, 4.0, 32.0);
        }
        pop();

        // 3. Orbiting BlueNoise(4) shaded sphere
        let ox = 64.0 + cos(angle) * 32.0;
        let oy = 64.0 + sin(angle) * 28.0;
        dither_for(DitherAlgorithm::BlueNoise, 4);
        for step in (0..=10).rev() {
            let r = 22.0 * (step as f32 + 1.0) / 11.0;
            let g = map(step as f32, 0.0, 10.0, 124.0, 16.0) as u8;
            fill(g);
            circle(ox, oy, r * 2.0);
        }

        // 4. Smooth full-128-gray bar along the bottom (dither explicitly off)
        no_dither_for();
        for x in 0..w {
            fill(map(x as f32, 0.0, w as f32, 0.0, 127.0) as u8);
            rect(x as f32, 114.0, 1.0, 14.0);
        }
    }
}

sketch!(DitherRegions);
