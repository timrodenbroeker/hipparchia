//! Sketch: Feedback trails combining canvas_to_texture(), a PixelShader reading
//! the previous frame's snapshot, and a 2D ComputeShader writing a texture that
//! is copied back to the canvas with texture_to_canvas().
//! Run with: cargo run --example feedback_trails

use hipparchia::prelude::*;

#[derive(Default)]
struct FeedbackTrails {
    prev_canvas: Texture,
    trail_tex: Texture,
    fade_compute: ComputeShader,
    compose_post: PixelShader,
}

impl Sketch for FeedbackTrails {
    fn setup(&mut self) {
        size(128, 128);
        zoom(4.0);
        dur(90);
        save_gif(20, 90, GifMode::EveryFrame);

        // Reusable canvas snapshot texture (refreshed each frame via canvas_to_texture()).
        self.prev_canvas = canvas_to_texture();
        // Persistent compute-written texture storing decaying trails + highlight layer.
        self.trail_tex = Texture::new(128, 128);

        // Compute pass: decay trail_tex slightly and blend in the latest canvas snapshot,
        // preserving highlighted pixels from the newly drawn dot.
        self.fade_compute = ComputeShader::new(
            r#"
            fn main(id: vec3u) {
                let prev = tex_load(trail, id.xy);
                let snap = tex_load(snap, id.xy);
                let decayed = tex_gray(prev) * 0.90;
                let fresh = tex_gray(snap);
                let gray = max(decayed, fresh);
                let hl = tex_is_highlight(snap);
                write_trail(id.xy, gray, hl);
            }
            "#,
        )
        .texture("trail", &self.trail_tex)
        .texture_read("snap", &self.prev_canvas);

        // PixelShader pass: read the previous canvas snapshot with a subtle echo offset
        // while keeping highlighted pixels bright.
        self.compose_post = PixelShader::new(
            r#"
            fn shade(uv: vec2f, color: vec4f) -> vec4f {
                let echo_uv = clamp(uv + vec2f(0.015, -0.015), vec2f(0.0), vec2f(1.0));
                let prev_px = tex_sample(prev, prev_sampler, echo_uv);
                let echo = select(tex_gray(prev_px) * 0.35, 0.75, tex_is_highlight(prev_px));
                let v = clamp(max(color.r, echo), 0.0, 1.0);
                return vec4f(vec3f(v), 1.0);
            }
            "#,
        )
        .uniform("prev", &self.prev_canvas);
    }

    fn draw(&mut self) {
        background(6);

        // Restore accumulated trails from the compute-written texture onto the canvas.
        texture_to_canvas(&self.trail_tex);

        // Draw an orbiting grayscale ring and a highlighted comet head on top.
        let t = progress() * std::f32::consts::TAU;
        let cx = 64.0 + (t).cos() * 38.0;
        let cy = 64.0 + (t * 2.0).sin() * 28.0;
        no_stroke();
        fill(120);
        circle(cx, cy, 14.0);
        highlight(HighlightColor::Cyan);
        circle(cx, cy, 6.0);

        // Apply the PixelShader reading the previous frame's canvas snapshot.
        draw_shader(&self.compose_post);

        // Refresh the reusable canvas snapshot (grey + highlight) and feed it into
        // the 2D compute shader to update trail_tex for the next frame.
        let snap = canvas_to_texture();
        self.compose_post.set("prev", &snap);
        self.fade_compute.set_texture("snap", &snap);
        dispatch_2d(
            &self.fade_compute,
            self.trail_tex.width(),
            self.trail_tex.height(),
        );
    }
}

sketch!(FeedbackTrails);
