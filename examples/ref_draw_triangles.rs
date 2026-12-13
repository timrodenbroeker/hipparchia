//! Demo for `draw_triangles`: draws a rotating 6-blade pinwheel (`TriangleList`, 3 vertices each).
//! Run: cargo run --example ref_draw_triangles -> ref_draw_triangles-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefDrawTriangles {
    fan: RenderShader,
}
impl Sketch for RefDrawTriangles {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.fan = RenderShader::new(
            r#"
            struct Varyings { shade: f32 }
            fn vertex(index: u32, instance: u32) -> Vertex {
                let tri = index / 3u;
                let corner = index % 3u;
                let base = (f32(tri) / 6.0 + u.progress) * 6.2831853;
                let center = u.resolution * 0.5;
                var pos = center;
                if corner == 1u {
                    pos = center + vec2f(cos(base), sin(base)) * 48.0;
                } else if corner == 2u {
                    pos = center + vec2f(cos(base + 0.52), sin(base + 0.52)) * 48.0;
                }
                return Vertex(pos, Varyings(f32(tri) / 6.0 * 0.65));
            }
            fn fragment(v: Varyings) -> vec4f {
                return vec4f(vec3f(v.shade), 1.0);
            }
            "#,
        );
    }
    fn draw(&mut self) {
        background(120);
        draw_triangles(&self.fan, 6 * 3);
    }
}
sketch!(RefDrawTriangles);
