//! Sketch: 1000 GPU particles seeded in setup() with a ComputeShader using
//! hash helpers, updated each frame in a flow field, and rendered with
//! draw_points_instanced — zero GPU-to-CPU readback.
//! Run with: cargo run --example compute_particles

use hipparchia::prelude::*;

const PARTICLE_COUNT: u32 = 1000;

#[derive(Default)]
struct ComputeParticles {
    particles: Buffer,
    init: ComputeShader,
    step: ComputeShader,
    render: RenderShader,
}

impl Sketch for ComputeParticles {
    fn setup(&mut self) {
        size(128, 128);
        zoom(4.0);
        dur(90);
        save_gif(20, 90, GifMode::EveryFrame);

        // Each Float4 stores (x, y, vx, vy) in canvas pixels.
        self.particles = Buffer::new::<Float4>(PARTICLE_COUNT);

        self.init = ComputeShader::new(
            r#"
            fn main(id: vec3u) {
                let r = hash12(f32(id.x) * 1.37 + 0.5);
                let v = (hash12(f32(id.x) * 3.11 + 17.0) - vec2f(0.5)) * 0.4;
                particles[id.x] = vec4f(r * u.resolution, v);
            }
            "#,
        )
        .buffer("particles", &self.particles);

        self.step = ComputeShader::new(
            r#"
            fn main(id: vec3u) {
                let p = particles[id.x];
                let n = simplex3d(vec3f(p.xy * 0.03, u.progress * 2.0));
                let angle = n * 6.2831853;
                let force = vec2f(cos(angle), sin(angle)) * 0.22;
                let vel = (p.zw + force) * 0.92;
                let pos = (p.xy + vel + u.resolution) % u.resolution;
                particles[id.x] = vec4f(pos, vel);
            }
            "#,
        )
        .buffer("particles", &self.particles);

        self.render = RenderShader::new(
            r#"
            struct Varyings {
                bright: f32,
            }

            fn vertex(index: u32, instance: u32) -> Vertex {
                let p = particles[instance];
                let speed = length(p.zw);
                let bright = clamp(0.35 + speed * 0.45, 0.25, 1.0);
                return Vertex(p.xy, Varyings(bright));
            }

            fn fragment(v: Varyings) -> vec4f {
                return vec4f(vec3f(v.bright), 1.0);
            }
            "#,
        )
        .buffer("particles", &self.particles);

        dispatch(&self.init, PARTICLE_COUNT);
    }

    fn draw(&mut self) {
        background(6);
        dispatch(&self.step, PARTICLE_COUNT);
        draw_points_instanced(&self.render, 1, PARTICLE_COUNT);
    }
}

sketch!(ComputeParticles);
