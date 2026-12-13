//! Demo for `draw_lines`: draws 24 rotating radial line segments (`LineList`, 2 vertices each).
//! Run: cargo run --example ref_draw_lines -> ref_draw_lines-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefDrawLines {
    spokes: RenderShader,
}
impl Sketch for RefDrawLines {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.spokes = RenderShader::new(
            r#"
            fn vertex(index: u32, instance: u32) -> Vertex {
                let seg = index / 2u;
                let end = index % 2u;
                let a = (f32(seg) / 24.0 + u.progress) * 6.2831853;
                let r = select(14.0, 52.0, end == 1u);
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
        draw_lines(&self.spokes, 24 * 2);
    }
}
sketch!(RefDrawLines);
