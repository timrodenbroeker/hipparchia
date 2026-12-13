//! Demo for `ComputeShader`: updates GPU particles in a `Buffer` each frame without CPU readback.
//! Run: cargo run --example ref_compute_shader -> ref_compute_shader-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
const COUNT: u32 = 128;
#[derive(Default)]
struct RefComputeShader {
    particles: Buffer,
    step: ComputeShader,
    render: RenderShader,
}
impl Sketch for RefComputeShader {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        let init: Vec<Float4> = (0..COUNT)
            .map(|i| {
                let a = i as f32 * 2.399963;
                let r = 10.0 + (i as f32 / COUNT as f32) * 44.0;
                Float4::new(64.0 + a.cos() * r, 64.0 + a.sin() * r, -a.sin(), a.cos())
            })
            .collect();
        self.particles = Buffer::from_slice(&init);
        self.step = ComputeShader::new(
            r#"
            fn main(id: vec3u) {
                let p = particles[id.x];
                let rel = p.xy - u.resolution * 0.5;
                let rot = rotate2d(rel, 6.2831853 / 30.0);
                particles[id.x] = vec4f(u.resolution * 0.5 + rot, p.zw);
            }
            "#,
        )
        .buffer("particles", &self.particles);
        self.render = RenderShader::new(
            r#"
            fn vertex(index: u32, instance: u32) -> Vertex {
                return Vertex(particles[index].xy);
            }
            fn fragment() -> vec4f {
                return vec4f(0.0, 0.0, 0.0, 1.0);
            }
            "#,
        )
        .buffer("particles", &self.particles);
    }
    fn draw(&mut self) {
        background(120);
        dispatch(&self.step, COUNT);
        draw_quads(&self.render, COUNT, 3.0);
    }
}
sketch!(RefComputeShader);
