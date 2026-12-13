//! Demo for `draw_lines_instanced`: draws an 8x8 grid of rotating instanced line segments.
//! Run: cargo run --example ref_draw_lines_instanced -> ref_draw_lines_instanced-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefDrawLinesInstanced {
    ticks: RenderShader,
}
impl Sketch for RefDrawLinesInstanced {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.ticks = RenderShader::new(
            r#"
            fn vertex(index: u32, instance: u32) -> Vertex {
                let col = f32(instance % 8u);
                let row = f32(instance / 8u);
                let center = vec2f(14.0 + col * 14.3, 14.0 + row * 14.3);
                let a = (col + row) * 0.35 + u.progress * 6.2831853;
                let sign = select(-1.0, 1.0, index == 1u);
                let pos = center + vec2f(cos(a), sin(a)) * 5.0 * sign;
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
        draw_lines_instanced(&self.ticks, 2, 64);
    }
}
sketch!(RefDrawLinesInstanced);
