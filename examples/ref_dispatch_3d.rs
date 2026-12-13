//! Demo for `dispatch_3d`: runs a 3D `ComputeShader` over a 4x4x4 lattice and projects it.
//! Run: cargo run --example ref_dispatch_3d -> ref_dispatch_3d-1.gif (128x128, 30 frames @ 15 fps)
use hipparchia::prelude::*;
#[derive(Default)]
struct RefDispatch3d {
    pts: Buffer,
    lattice: ComputeShader,
    render: RenderShader,
}
impl Sketch for RefDispatch3d {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
        save_gif(15, 30, GifMode::EveryFrame);
        self.pts = Buffer::new::<Vec3>(64);
        self.lattice = ComputeShader::new(
            r#"
            fn main(id: vec3u) {
                let idx = id.x + id.y * 4u + id.z * 16u;
                let p = (vec3f(id) - vec3f(1.5)) * 18.0;
                let a = u.progress * 6.2831853;
                let rx = p.x * cos(a) - p.z * sin(a);
                let rz = p.x * sin(a) + p.z * cos(a);
                let ry = p.y * cos(0.45) - rz * sin(0.45);
                let dz = p.y * sin(0.45) + rz * cos(0.45);
                pts[idx] = vec3f(64.0 + rx, 64.0 + ry, dz);
            }
            "#,
        )
        .buffer("pts", &self.pts);
        self.render = RenderShader::new(
            r#"
            struct Varyings { shade: f32 }
            fn vertex(index: u32, instance: u32) -> Vertex {
                let p = pts[index];
                let shade = clamp(0.5 - p.z / 90.0, 0.0, 0.75);
                return Vertex(p.xy, Varyings(shade));
            }
            fn fragment(v: Varyings) -> vec4f {
                return vec4f(vec3f(v.shade), 1.0);
            }
            "#,
        )
        .buffer("pts", &self.pts);
    }
    fn draw(&mut self) {
        background(120);
        dispatch_3d(&self.lattice, 4, 4, 4);
        draw_quads(&self.render, 64, 4.0);
    }
}
sketch!(RefDispatch3d);
