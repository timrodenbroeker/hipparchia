//! Demo for `dither_for`: left half dithered with 4x4 Bayer, right half with
//! 128x128 BlueNoise on the same gradient, plus two moving shaded discs with
//! their own per-draw algorithms and color counts.
//! Run: cargo run --example ref_dither_for -> ref_dither_for-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefDitherFor;
impl Sketch for RefDitherFor {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
    }
    fn draw(&mut self) {
        let w = width();
        let h = height();
        let half = w as f32 * 0.5;
        no_stroke();
        // Left half: Bayer (3 gray levels)
        dither_for(DitherAlgorithm::Bayer, 3);
        for y in 0..h {
            fill(map(y as f32, 0.0, h as f32, 8.0, 120.0) as u8);
            rect(0.0, y as f32, half, 1.0);
        }
        // Right half: BlueNoise (3 gray levels) on the same gradient
        dither_for(DitherAlgorithm::BlueNoise, 3);
        for y in 0..h {
            fill(map(y as f32, 0.0, h as f32, 8.0, 120.0) as u8);
            rect(half, y as f32, half, 1.0);
        }
        // Moving shaded discs: BlueNoise(4) over the Bayer half, Bayer(2) over BlueNoise
        let angle = (frame_count() as f32 - 1.0) / 30.0 * 360.0;
        let cy = 64.0 + sin(angle) * 26.0;
        dither_for(DitherAlgorithm::BlueNoise, 4);
        for step in (0..=8).rev() {
            let r = 22.0 * (step as f32 + 1.0) / 9.0;
            fill(map(step as f32, 0.0, 8.0, 120.0, 20.0) as u8);
            circle(32.0, cy, r * 2.0);
        }
        dither_for(DitherAlgorithm::Bayer, 2);
        for step in (0..=8).rev() {
            let r = 22.0 * (step as f32 + 1.0) / 9.0;
            fill(map(step as f32, 0.0, 8.0, 120.0, 20.0) as u8);
            circle(96.0, 128.0 - cy, r * 2.0);
        }
    }
}
sketch!(RefDitherFor);
