//! Demo for `canvas_to_texture`: snapshots the canvas into one reusable `Texture` for feedback echo.
//! Run: cargo run --example ref_canvas_to_texture -> ref_canvas_to_texture-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefCanvasToTexture {
    prev: Texture,
    echo: PixelShader,
}
impl Sketch for RefCanvasToTexture {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.prev = canvas_to_texture();
        self.echo = PixelShader::new(
            r#"
            fn shade(uv: vec2f, color: vec4f) -> vec4f {
                let p = tex_gray(tex_sample(prev, prev_sampler, uv));
                let v = max(color.r, p * 0.82);
                return vec4f(vec3f(v), 1.0);
            }
            "#,
        )
        .uniform("prev", &self.prev);
    }
    fn draw(&mut self) {
        background(0);
        let a = progress() * 360.0;
        no_stroke();
        fill(127);
        circle(64.0 + cos(a) * 38.0, 64.0 + sin(a) * 38.0, 18.0);
        draw_shader(&self.echo);
        let snap = canvas_to_texture();
        self.echo.set("prev", &snap);
    }
}
sketch!(RefCanvasToTexture);
