//! Demo for `time`: a circle oscillating smoothly using elapsed seconds from `time()`.
//! Run: cargo run --example ref_time -> ref_time-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefTime;
impl Sketch for RefTime {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
    }
    fn draw(&mut self) {
        background(120);
        no_stroke();
        fill(0);
        let x = 64.0 + sin(time() * 180.0) * 40.0;
        circle(x, 64.0, 24.0);
    }
}
sketch!(RefTime);
