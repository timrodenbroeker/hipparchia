//! Demo for `texture_to_canvas`: copies a compute-written `Texture` onto the canvas in draw order.
//! Run: cargo run --example ref_texture_to_canvas -> ref_texture_to_canvas-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefTextureToCanvas {
    tex: Texture,
    fill_tex: ComputeShader,
}
impl Sketch for RefTextureToCanvas {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.tex = Texture::new(128, 128);
        self.fill_tex = ComputeShader::new(
            r#"
            fn main(id: vec3u) {
                let uv = vec2f(id.xy) / u.resolution;
                let v = 0.5 + 0.5 * sin((uv.x + uv.y) * 18.849556 - u.progress * 6.2831853);
                write_out(id.xy, v, false);
            }
            "#,
        )
        .texture("out", &self.tex);
    }
    fn draw(&mut self) {
        dispatch_2d(&self.fill_tex, self.tex.width(), self.tex.height());
        texture_to_canvas(&self.tex);
    }
}
sketch!(RefTextureToCanvas);
