//! Demo for `canvas_to_texture_new`: captures a fresh `Texture` snapshot once and overlays it.
//! Run: cargo run --example ref_canvas_to_texture_new -> ref_canvas_to_texture_new-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefCanvasToTextureNew {
    saved: Texture,
    overlay: PixelShader,
}
impl Sketch for RefCanvasToTextureNew {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.saved = Texture::new(128, 128);
        self.overlay = PixelShader::new(
            r#"
            fn shade(uv: vec2f, color: vec4f) -> vec4f {
                let s = tex_gray(tex_sample(saved, saved_sampler, uv));
                return vec4f(vec3f(min(color.r, mix(1.0, s, 0.5))), 1.0);
            }
            "#,
        )
        .uniform("saved", &self.saved);
    }
    fn draw(&mut self) {
        if frame_count() == 1 {
            background(127);
            no_stroke();
            fill(0);
            rect(20.0, 20.0, 48.0, 48.0);
            self.saved = canvas_to_texture_new(); // independent snapshot kept across frames
            self.overlay.set("saved", &self.saved);
        }
        background(120);
        no_stroke();
        fill(0);
        let a = progress() * 360.0;
        circle(64.0 + cos(a) * 32.0, 64.0 + sin(a) * 32.0, 24.0);
        draw_shader(&self.overlay);
    }
}
sketch!(RefCanvasToTextureNew);
