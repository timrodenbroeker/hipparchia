//! Demo for `draw_points_instanced`: draws 8 concentric point rings (32 points per instance).
//! Run: cargo run --example ref_draw_points_instanced -> ref_draw_points_instanced-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefDrawPointsInstanced {
    rings: RenderShader,
}
impl Sketch for RefDrawPointsInstanced {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.rings = RenderShader::new(
            r#"
            fn vertex(index: u32, instance: u32) -> Vertex {
                let dir = select(-1.0, 1.0, instance % 2u == 0u);
                let r = 10.0 + f32(instance) * 6.5;
                let a = (f32(index) / 32.0 + dir * u.progress) * 6.2831853;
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
        draw_points_instanced(&self.rings, 32, 8);
    }
}
sketch!(RefDrawPointsInstanced);
