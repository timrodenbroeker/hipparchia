//! Demo for `RenderShader`: custom WGSL vertex + fragment shader with `Varyings`.
//! Run: cargo run --example ref_render_shader -> ref_render_shader-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefRenderShader {
    shader: RenderShader,
}
impl Sketch for RefRenderShader {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.shader = RenderShader::new(
            r#"
            struct Varyings {
                shade: f32,
            }
            fn vertex(index: u32, instance: u32) -> Vertex {
                var angles = array<f32, 3>(0.0, 2.0943951, 4.1887902);
                let a = angles[index] + u.progress * 6.2831853;
                let pos = u.resolution * 0.5 + vec2f(cos(a), sin(a)) * 46.0;
                return Vertex(pos, Varyings(f32(index) / 2.0));
            }
            fn fragment(v: Varyings) -> vec4f {
                return vec4f(vec3f(v.shade), 1.0);
            }
            "#,
        );
    }
    fn draw(&mut self) {
        background(120);
        draw_triangles(&self.shader, 3);
    }
}
sketch!(RefRenderShader);
