//! Sketch: 3D spinning cube rendered with a clip-space RenderShader, depth buffer,
//! and Matrix4 model/view/projection uniforms.
//! Run with: cargo run --example spinning_cube

use hipparchia::prelude::*;

fn mat4_perspective(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Matrix4 {
    let f = 1.0 / (fov_y_rad * 0.5).tan();
    let nf = 1.0 / (near - far);
    // WebGPU clip-space depth is [0, 1] (z_ndc = 0 at near, 1 at far).
    Matrix4::new(
        Float4::new(f / aspect, 0.0, 0.0, 0.0),
        Float4::new(0.0, f, 0.0, 0.0),
        Float4::new(0.0, 0.0, far * nf, -1.0),
        Float4::new(0.0, 0.0, near * far * nf, 0.0),
    )
}

fn mat4_translate(x: f32, y: f32, z: f32) -> Matrix4 {
    Matrix4::new(
        Float4::new(1.0, 0.0, 0.0, 0.0),
        Float4::new(0.0, 1.0, 0.0, 0.0),
        Float4::new(0.0, 0.0, 1.0, 0.0),
        Float4::new(x, y, z, 1.0),
    )
}

fn mat4_rotate_x(angle: f32) -> Matrix4 {
    let (s, c) = angle.sin_cos();
    Matrix4::new(
        Float4::new(1.0, 0.0, 0.0, 0.0),
        Float4::new(0.0, c, s, 0.0),
        Float4::new(0.0, -s, c, 0.0),
        Float4::new(0.0, 0.0, 0.0, 1.0),
    )
}

fn mat4_rotate_y(angle: f32) -> Matrix4 {
    let (s, c) = angle.sin_cos();
    Matrix4::new(
        Float4::new(c, 0.0, -s, 0.0),
        Float4::new(0.0, 1.0, 0.0, 0.0),
        Float4::new(s, 0.0, c, 0.0),
        Float4::new(0.0, 0.0, 0.0, 1.0),
    )
}

#[derive(Default)]
struct SpinningCube {
    cube: RenderShader,
    proj: Matrix4,
    view: Matrix4,
}

impl Sketch for SpinningCube {
    fn setup(&mut self) {
        size(128, 128);
        zoom(4.0);
        dur(90);
        dither(DitherAlgorithm::Bayer, 4);
        save_gif(20, 90, GifMode::EveryFrame);

        self.proj = mat4_perspective(50.0_f32.to_radians(), 1.0, 0.1, 20.0);
        self.view = mat4_translate(0.0, 0.0, -3.2);

        // Returning Vertex(vec4f, Varyings(...)) enables clip-space 3D mode with
        // automatic LessEqual depth testing.
        self.cube = RenderShader::new(
            r#"
            struct Varyings {
                shade: f32,
                uv: vec2f,
            }

            fn vertex(index: u32, instance: u32) -> Vertex {
                var corners = array<vec3f, 8>(
                    vec3f(-0.75, -0.75,  0.75), vec3f( 0.75, -0.75,  0.75),
                    vec3f( 0.75,  0.75,  0.75), vec3f(-0.75,  0.75,  0.75),
                    vec3f(-0.75, -0.75, -0.75), vec3f( 0.75, -0.75, -0.75),
                    vec3f( 0.75,  0.75, -0.75), vec3f(-0.75,  0.75, -0.75),
                );
                var face_idx = array<u32, 36>(
                    0u, 1u, 2u, 0u, 2u, 3u, // front (+Z)
                    5u, 4u, 7u, 5u, 7u, 6u, // back (-Z)
                    4u, 0u, 3u, 4u, 3u, 7u, // left (-X)
                    1u, 5u, 6u, 1u, 6u, 2u, // right (+X)
                    3u, 2u, 6u, 3u, 6u, 7u, // top (+Y)
                    4u, 5u, 1u, 4u, 1u, 0u, // bottom (-Y)
                );
                var face_normals = array<vec3f, 6>(
                    vec3f( 0.0,  0.0,  1.0),
                    vec3f( 0.0,  0.0, -1.0),
                    vec3f(-1.0,  0.0,  0.0),
                    vec3f( 1.0,  0.0,  0.0),
                    vec3f( 0.0,  1.0,  0.0),
                    vec3f( 0.0, -1.0,  0.0),
                );
                var quad_uvs = array<vec2f, 6>(
                    vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0),
                    vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0),
                );

                let face = index / 6u;
                let corner = index % 6u;
                let local = corners[face_idx[index]];
                let world_n = normalize((u.model * vec4f(face_normals[face], 0.0)).xyz);
                let light = normalize(vec3f(0.5, 0.75, 0.85));
                let diff = max(dot(world_n, light), 0.0);
                let shade = 0.18 + 0.82 * diff;

                let clip = u.proj * u.view * u.model * vec4f(local, 1.0);
                return Vertex(clip, Varyings(shade, quad_uvs[corner]));
            }

            fn fragment(v: Varyings) -> vec4f {
                let border = min(min(v.uv.x, 1.0 - v.uv.x), min(v.uv.y, 1.0 - v.uv.y));
                let edge = smoothstep(0.02, 0.07, border);
                let lum = v.shade * mix(0.45, 1.0, edge);
                return vec4f(vec3f(lum), 1.0);
            }
            "#,
        )
        .uniform("model", Matrix4::identity())
        .uniform("view", self.view)
        .uniform("proj", self.proj);
    }

    fn draw(&mut self) {
        background(10);

        let tau = std::f32::consts::TAU;
        let angle_y = progress() * tau;
        let angle_x = 0.55 + (progress() * tau).sin() * 0.35;
        let model = mat4_rotate_y(angle_y) * mat4_rotate_x(angle_x);
        self.cube.set("model", model);

        draw_triangles(&self.cube, 36);
    }
}

sketch!(SpinningCube);
