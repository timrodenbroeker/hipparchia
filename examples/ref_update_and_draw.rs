//! Demo for `update_and_draw`: updates and draws mixed `Thing` items in one `List`.
//! Run: cargo run --example ref_update_and_draw -> ref_update_and_draw-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
struct Drop {
    x: f32,
    y: f32,
}
impl Thing for Drop {
    fn update(&mut self) {
        self.y = (self.y + 4.0) % height() as f32;
    }
    fn draw(&self) {
        rect(self.x, self.y, 2.0, 12.0);
    }
}
struct CenterDot;
impl Thing for CenterDot {
    fn draw(&self) {
        circle(64.0, 64.0, 24.0);
    }
}
#[derive(Default)]
struct RefUpdateAndDraw {
    things: List<Box<dyn Thing>>,
}
impl Sketch for RefUpdateAndDraw {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        for i in 0..16 {
            self.things.add_thing(Drop {
                x: i as f32 * 8.0 + 3.0,
                y: (i * 19 % 128) as f32,
            });
        }
        self.things.add_thing(CenterDot);
    }
    fn draw(&mut self) {
        background(120);
        no_stroke();
        fill(0);
        update_and_draw(&mut self.things);
    }
}
sketch!(RefUpdateAndDraw);
