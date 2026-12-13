//! Sketch: orbiting instanced points drawn with a custom WGSL RenderShader,
//! reacting to the mouse cursor (falling back to the canvas center when idle).
//! Run with: cargo run --example render_shader

use hipparchia::prelude::*;

#[derive(Default)]
struct OrbitField {
    points: RenderShader,
}

impl Sketch for OrbitField {
    fn setup(&mut self) {
        size(128, 128);
        zoom(4.0);
        dur(60);
        save_gif(20, 60, GifMode::EveryFrame);

        self.points = RenderShader::new(
            r#"
            struct Varyings {
                bright: f32,
            }

            fn vertex(index: u32, instance: u32) -> Vertex {
                let seed = hash12(f32(instance) * 1.37);
                let radius = 8.0 + seed.x * 52.0;
                let turns = 1.0 + floor(seed.y * 3.0);
                let angle = seed.y * 6.2831853 + u.progress * 6.2831853 * turns;

                let has_mouse = step(0.5, length(u.mouse));
                let center = mix(u.resolution * 0.5, u.mouse, has_mouse);
                let pull = select(1.0, 0.7, u.mouse_pressed > 0.5);
                let pos = center + vec2f(cos(angle), sin(angle)) * radius * pull * u.spread;
                let bright = 0.25 + 0.75 * (1.0 - seed.x);
                return Vertex(pos, Varyings(bright));
            }

            fn fragment(v: Varyings) -> vec4f {
                return vec4f(vec3f(v.bright), 1.0);
            }
            "#,
        )
        .uniform("spread", 1.0);
    }

    fn draw(&mut self) {
        background(6);
        let pulse = 0.92 + 0.08 * sin(progress() * 360.0);
        self.points.set("spread", pulse);
        draw_points_instanced(&self.points, 1, 2048);
    }
}

sketch!(OrbitField);
