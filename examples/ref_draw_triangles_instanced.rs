//! Demo for `draw_triangles_instanced`: draws a ring of 12 rotating triangles (`3` verts each).
//! Run: cargo run --example ref_draw_triangles_instanced -> ref_draw_triangles_instanced-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefDrawTrianglesInstanced {
    tris: RenderShader,
}
impl Sketch for RefDrawTrianglesInstanced {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.tris = RenderShader::new(
            r#"
            fn vertex(index: u32, instance: u32) -> Vertex {
                let orbit = (f32(instance) / 12.0 + u.progress) * 6.2831853;
                let center = u.resolution * 0.5 + vec2f(cos(orbit), sin(orbit)) * 40.0;
                let a = orbit + f32(index) * 2.0943951;
                let pos = center + vec2f(cos(a), sin(a)) * 10.0;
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
        draw_triangles_instanced(&self.tris, 3, 12);
    }
}
sketch!(RefDrawTrianglesInstanced);
