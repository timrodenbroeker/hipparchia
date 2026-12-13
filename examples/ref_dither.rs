//! Demo for `dither`: vertical gray gradient + moving circle quantized to 3 gray levels.
//! Run: cargo run --example ref_dither -> ref_dither-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefDither;
impl Sketch for RefDither {
    fn setup(&mut self) {
        size(128, 128);
        dither(DitherAlgorithm::Floyd, 3);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
    }
    fn draw(&mut self) {
        no_stroke();
        for y in 0..height() {
            let level = map(y as f32, 0.0, height() as f32, 0.0, 127.0) as u8;
            fill(level);
            rect(0.0, y as f32, width() as f32, 1.0);
        }
        let x = map(frame_count() as f32, 1.0, 30.0, 16.0, 112.0);
        fill(127);
        circle(x, 64.0, 32.0);
    }
}
sketch!(RefDither);
