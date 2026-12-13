//! Demo for `dispatch`: runs a 1D `ComputeShader` over 32 elements to animate a wave.
//! Run: cargo run --example ref_dispatch -> ref_dispatch-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
const COUNT: u32 = 32;
#[derive(Default)]
struct RefDispatch {
    pos: Buffer,
    wave: ComputeShader,
    dots: RenderShader,
}
impl Sketch for RefDispatch {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.pos = Buffer::new::<Vec2>(COUNT);
        self.wave = ComputeShader::new(
            r#"
            fn main(id: vec3u) {
                let t = f32(id.x) / 31.0;
                let x = 10.0 + t * 108.0;
                let y = 64.0 + sin(t * 12.566371 + u.progress * 6.2831853) * 36.0;
                pos[id.x] = vec2f(x, y);
            }
            "#,
        )
        .buffer("pos", &self.pos);
        self.dots = RenderShader::new(
            r#"
            fn vertex(index: u32, instance: u32) -> Vertex {
                return Vertex(pos[index]);
            }
            fn fragment() -> vec4f {
                return vec4f(0.0, 0.0, 0.0, 1.0);
            }
            "#,
        )
        .buffer("pos", &self.pos);
    }
    fn draw(&mut self) {
        background(120);
        dispatch(&self.wave, COUNT);
        draw_quads(&self.dots, COUNT, 4.0);
    }
}
sketch!(RefDispatch);
