//! Demo for `draw_quads_instanced`: expands an 8x8 grid of instanced vertices into waving squares.
//! Run: cargo run --example ref_draw_quads_instanced -> ref_draw_quads_instanced-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefDrawQuadsInstanced {
    grid: RenderShader,
}
impl Sketch for RefDrawQuadsInstanced {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.grid = RenderShader::new(
            r#"
            struct Varyings { shade: f32 }
            fn vertex(index: u32, instance: u32) -> Vertex {
                let col = f32(instance % 8u);
                let row = f32(instance / 8u);
                let wave = sin((col + row) * 0.6 + u.progress * 6.2831853);
                let pos = vec2f(15.0 + col * 14.0, 15.0 + row * 14.0 + wave * 4.0);
                return Vertex(pos, Varyings(0.35 - wave * 0.35));
            }
            fn fragment(v: Varyings) -> vec4f {
                return vec4f(vec3f(v.shade), 1.0);
            }
            "#,
        );
    }
    fn draw(&mut self) {
        background(120);
        draw_quads_instanced(&self.grid, 1, 64, 6.0);
    }
}
sketch!(RefDrawQuadsInstanced);
