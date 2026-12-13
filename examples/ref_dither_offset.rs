//! Demo for `dither_offset`: scrolling gradient and shaded disc with the BlueNoise
//! threshold map shifted each frame so the dither dots travel with the scroll.
//! Run: cargo run --example ref_dither_offset -> ref_dither_offset-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefDitherOffset;
impl Sketch for RefDitherOffset {
    fn setup(&mut self) {
        size(128, 128);
        dither(DitherAlgorithm::BlueNoise, 3);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
    }
    fn draw(&mut self) {
        let w = width() as i32;
        let shift = ((frame_count() as i32 - 1) * w) / 30;
        dither_offset(shift, 0);
        no_stroke();
        for x in 0..w {
            let u = (x - shift).rem_euclid(w) as f32 / w as f32;
            let wave = 0.5 - 0.5 * cos(u * std::f32::consts::TAU);
            fill((wave * 110.0) as u8);
            rect(x as f32, 0.0, 1.0, height() as f32);
        }
        let cx = (64 + shift).rem_euclid(w) as f32;
        for step in (0..=8).rev() {
            let r = 24.0 * (step as f32 + 1.0) / 9.0;
            let g = map(step as f32, 0.0, 8.0, 127.0, 32.0) as u8;
            fill(g);
            circle(cx, 64.0, r * 2.0);
            circle(cx - w as f32, 64.0, r * 2.0);
            circle(cx + w as f32, 64.0, r * 2.0);
        }
    }
}
sketch!(RefDitherOffset);
