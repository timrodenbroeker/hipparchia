//! Demo for `Buffer`: uploads `Vec2` positions to a GPU storage buffer and renders them.
//! Run: cargo run --example ref_buffer -> ref_buffer-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefBuffer {
    points: Buffer,
    shader: RenderShader,
}
impl Sketch for RefBuffer {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.points = Buffer::new::<Vec2>(24);
        self.shader = RenderShader::new(
            r#"
            fn vertex(index: u32, instance: u32) -> Vertex {
                return Vertex(points[index]);
            }
            fn fragment() -> vec4f {
                return vec4f(0.0, 0.0, 0.0, 1.0);
            }
            "#,
        )
        .buffer("points", &self.points);
    }
    fn draw(&mut self) {
        background(120);
        let phase = progress() * 360.0;
        let data: Vec<Vec2> = (0..24)
            .map(|i| {
                let a = i as f32 * 15.0 + phase;
                let x = 64.0 + cos(a) * 44.0;
                let y = 64.0 + sin(a * 2.0) * 34.0;
                Vec2::new(x, y)
            })
            .collect();
        self.points.write(&data);
        draw_quads(&self.shader, self.points.len(), 5.0);
    }
}
sketch!(RefBuffer);
