//! Demo for `clear_depth`: clears the 3D depth buffer so a farther second 3D pass draws on top.
//! Run: cargo run --example ref_clear_depth -> ref_clear_depth-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefClearDepth {
    quad: RenderShader,
}
impl Sketch for RefClearDepth {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.quad = RenderShader::new(
            r#"
            fn vertex(index: u32, instance: u32) -> Vertex {
                var c = array<vec2f, 6>(
                    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
                    vec2f(-1.0, -1.0), vec2f(1.0,  1.0), vec2f(-1.0, 1.0),
                );
                let p = rotate2d(c[index] * u.scale, u.angle);
                return Vertex(vec4f(p, u.depth, 1.0));
            }
            fn fragment() -> vec4f {
                return vec4f(vec3f(u.gray), 1.0);
            }
            "#,
        )
        .uniform("scale", 0.55_f32)
        .uniform("angle", 0.0_f32)
        .uniform("depth", 0.2_f32)
        .uniform("gray", 0.5_f32);
    }
    fn draw(&mut self) {
        background(120);
        let a = progress() * std::f32::consts::TAU;
        self.quad.set("scale", 0.6_f32);
        self.quad.set("angle", a);
        self.quad.set("depth", 0.2_f32); // near
        self.quad.set("gray", 0.45_f32);
        draw_triangles(&self.quad, 6);
        clear_depth(); // reset depth so the farther quad below still lands on top
        self.quad.set("scale", 0.35_f32);
        self.quad.set("angle", -a);
        self.quad.set("depth", 0.8_f32); // farther, yet visible thanks to clear_depth()
        self.quad.set("gray", 0.0_f32);
        draw_triangles(&self.quad, 6);
    }
}
sketch!(RefClearDepth);
