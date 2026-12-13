//! Demo for `Texture`: loads a repeating GPU texture and scrolls it in a `PixelShader`.
//! Run: cargo run --example ref_texture -> ref_texture-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefTexture {
    tex: Texture,
    shader: PixelShader,
}
impl Sketch for RefTexture {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.tex = Texture::from_image("examples/img/hipparchia.png").repeat();
        self.shader = PixelShader::new(
            r#"
            fn shade(uv: vec2f, color: vec4f) -> vec4f {
                let px = tex_sample(img, img_sampler, uv * 2.0 + vec2f(u.progress, 0.0));
                let g = mix(color.r, tex_gray(px), tex_alpha(px));
                return vec4f(vec3f(g), 1.0);
            }
            "#,
        )
        .uniform("img", &self.tex);
    }
    fn draw(&mut self) {
        background(120);
        draw_shader(&self.shader);
    }
}
sketch!(RefTexture);
