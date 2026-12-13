//! Demo for `draw_quads`: expands 16 vertices into centered 6x6 pixel squares around a circle.
//! Run: cargo run --example ref_draw_quads -> ref_draw_quads-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefDrawQuads {
    dots: RenderShader,
}
impl Sketch for RefDrawQuads {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.dots = RenderShader::new(
            r#"
            struct Varyings { shade: f32 }
            fn vertex(index: u32, instance: u32) -> Vertex {
                let t = f32(index) / 16.0;
                let a = (t + u.progress) * 6.2831853;
                let pos = u.resolution * 0.5 + vec2f(cos(a), sin(a)) * 42.0;
                return Vertex(pos, Varyings(t * 0.65));
            }
            fn fragment(v: Varyings) -> vec4f {
                return vec4f(vec3f(v.shade), 1.0);
            }
            "#,
        );
    }
    fn draw(&mut self) {
        background(120);
        draw_quads(&self.dots, 16, 6.0);
    }
}
sketch!(RefDrawQuads);
