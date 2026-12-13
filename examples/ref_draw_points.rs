//! Demo for `draw_points`: draws 256 1x1 pixel points along a rotating spiral.
//! Run: cargo run --example ref_draw_points -> ref_draw_points-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefDrawPoints {
    points: RenderShader,
}
impl Sketch for RefDrawPoints {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.points = RenderShader::new(
            r#"
            fn vertex(index: u32, instance: u32) -> Vertex {
                let t = f32(index) / 256.0;
                let a = t * 37.699112 + u.progress * 6.2831853;
                let r = 4.0 + t * 52.0;
                let pos = u.resolution * 0.5 + vec2f(cos(a), sin(a)) * r;
                return Vertex(pos);
            }
            fn fragment() -> vec4f {
                return vec4f(0.0, 0.0, 0.0, 1.0);
            }
            "#,
        );
    }
    fn draw(&mut self) {
        background(120);
        draw_points(&self.points, 256);
    }
}
sketch!(RefDrawPoints);
