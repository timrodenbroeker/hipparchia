//! Demo for `progress`: a dot orbiting seamlessly over `dur(30)` using `progress()` in [0, 1).
//! Run: cargo run --example ref_progress -> ref_progress-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefProgress;
impl Sketch for RefProgress {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
    }
    fn draw(&mut self) {
        background(120);
        let a = progress() * 360.0;
        no_fill();
        stroke(80);
        circle(64.0, 64.0, 76.0);
        no_stroke();
        fill(0);
        circle(64.0 + cos(a) * 38.0, 64.0 + sin(a) * 38.0, 16.0);
    }
}
sketch!(RefProgress);
