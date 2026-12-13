//! Demo for `draw_shader`: processes shapes drawn before it; shapes drawn after stay untouched.
//! Run: cargo run --example ref_draw_shader -> ref_draw_shader-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefDrawShader {
    shader: PixelShader,
}
impl Sketch for RefDrawShader {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.shader = PixelShader::new(
            r#"
            fn shade(uv: vec2f, color: vec4f) -> vec4f {
                let wave = sin(uv.y * 25.13274 + u.progress * 6.2831853) * 0.05;
                let s = canvas(vec2f(uv.x + wave, uv.y));
                return vec4f(vec3f(1.0 - s.r), 1.0);
            }
            "#,
        );
    }
    fn draw(&mut self) {
        background(120);
        no_stroke();
        fill(0);
        rect(24.0, 24.0, 80.0, 80.0);
        draw_shader(&self.shader); // warps + inverts only the rect above
        fill(0);
        circle(64.0, 64.0, 32.0); // drawn after: lands crisp on top
    }
}
sketch!(RefDrawShader);
