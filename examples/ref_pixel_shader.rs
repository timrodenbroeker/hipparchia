//! Demo for `PixelShader`: warps the drawn canvas with a looping WGSL fragment shader.
//! Run: cargo run --example ref_pixel_shader -> ref_pixel_shader-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefPixelShader {
    shader: PixelShader,
}
impl Sketch for RefPixelShader {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.shader = PixelShader::new(
            r#"
            fn shade(uv: vec2f, color: vec4f) -> vec4f {
                let shift = sin(uv.y * 18.849556 + u.progress * 6.2831853) * 0.06;
                return canvas(vec2f(uv.x + shift, uv.y));
            }
            "#,
        );
    }
    fn draw(&mut self) {
        background(120);
        no_stroke();
        fill(0);
        for i in 0..8 {
            rect(i as f32 * 16.0, 0.0, 8.0, 128.0);
        }
        draw_shader(&self.shader);
    }
}
sketch!(RefPixelShader);
