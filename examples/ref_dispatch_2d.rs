//! Demo for `dispatch_2d`: runs a 2D `ComputeShader` across every pixel of a 128x128 `Texture`.
//! Run: cargo run --example ref_dispatch_2d -> ref_dispatch_2d-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefDispatch2d {
    tex: Texture,
    ripple: ComputeShader,
}
impl Sketch for RefDispatch2d {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.tex = Texture::new(128, 128);
        self.ripple = ComputeShader::new(
            r#"
            fn main(id: vec3u) {
                let p = vec2f(id.xy) - u.resolution * 0.5;
                let d = length(p);
                let wave = 0.5 + 0.5 * sin(d * 0.35 - u.progress * 6.2831853);
                let v = floor(wave * 3.99) / 3.0;
                write_out(id.xy, v, false);
            }
            "#,
        )
        .texture("out", &self.tex);
    }
    fn draw(&mut self) {
        dispatch_2d(&self.ripple, 128, 128);
        texture_to_canvas(&self.tex);
    }
}
sketch!(RefDispatch2d);
