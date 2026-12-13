//! Keeps the native `hipparchia::prelude` and the wasm32 guest
//! `hipparchia_sketch::prelude` strictly in step: every exported function
//! signature, enum variant, constant, trait, type alias, and macro must match.

macro_rules! check_prelude_api {
    ($mod_name:ident, $krate:ident) => {
        #[allow(dead_code)]
        mod $mod_name {
            use $krate::prelude::*;

            pub fn verify_signatures() {
                // Constants
                let _: u32 = MAX_SIZE;
                let _: u8 = GRAY_LEVELS;

                // Enums & variants
                let _ = [
                    HighlightColor::Red,
                    HighlightColor::Green,
                    HighlightColor::Blue,
                    HighlightColor::Yellow,
                    HighlightColor::Magenta,
                    HighlightColor::Cyan,
                ];
                let _ = StrokeCap::Rect;
                let _ = [
                    DitherAlgorithm::Floyd,
                    DitherAlgorithm::Bayer,
                    DitherAlgorithm::BlueNoise,
                ];
                let _ = [GifMode::EveryFrame, GifMode::OnKey];
                let _ = [
                    RectMode::Corner,
                    RectMode::Corners,
                    RectMode::Center,
                    RectMode::Radius,
                ];
                let _ = [
                    EllipseMode::Center,
                    EllipseMode::Radius,
                    EllipseMode::Corner,
                    EllipseMode::Corners,
                ];

                // Canvas & frame values
                let _: fn() -> u32 = width;
                let _: fn() -> u32 = height;
                let _: fn() -> u64 = frame_count;
                let _: fn() -> f32 = mouse_x;
                let _: fn() -> f32 = mouse_y;
                let _: fn() -> bool = mouse_pressed;
                let _: fn() -> f32 = time;
                let _: fn() -> f32 = progress;

                // Lifecycle & canvas config
                let _: fn() = exit;
                let _: fn(&'static str) = log;
                let _: fn(String) = log;
                let _: fn(u64) = dur;
                let _: fn(u32, u32) = size;
                let _: fn(f32) = zoom;

                // Color & style
                let _: fn(u8) = background;
                let _: fn(u8) = fill;
                let _: fn(HighlightColor) = highlight;
                let _: fn() = no_fill;
                let _: fn(u8) = stroke;
                let _: fn(f32) = stroke_weight;
                let _: fn(StrokeCap) = stroke_cap;
                let _: fn() = no_stroke;

                // Shapes
                let _: fn(f32, f32, f32, f32) = line;
                let _: fn(f32, f32, f32, f32) = rect;
                let _: fn(f32, f32, f32) = square;
                let _: fn(f32, f32, f32) = circle;
                let _: fn(f32, f32, f32, f32) = ellipse;

                // Modes
                let _: fn(RectMode) = rect_mode;
                let _: fn(EllipseMode) = ellipse_mode;

                // Transform stack
                let _: fn() = push;
                let _: fn() = pop;
                let _: fn(f32, f32) = translate;
                let _: fn(f32) = rotate;
                let _: fn(f32, f32) = scale;
                let _: fn(f32) = scale_uniform;

                // Post-processing
                let _: fn(DitherAlgorithm, u8) = dither;
                let _: fn(i32, i32) = dither_offset;
                let _: fn(DitherAlgorithm, u8) = dither_for;
                let _: fn() = no_dither_for;
                let _: fn() = dither_for_reset;

                // GPU (shaders, compute, buffers & textures)
                let _: fn(&PixelShader) = draw_shader;
                let _: fn(&RenderShader, u32) = draw_points;
                let _: fn(&RenderShader, u32) = draw_lines;
                let _: fn(&RenderShader, u32) = draw_triangles;
                let _: fn(&RenderShader, u32, f32) = draw_quads;
                let _: fn(&RenderShader, u32, u32) = draw_points_instanced;
                let _: fn(&RenderShader, u32, u32) = draw_lines_instanced;
                let _: fn(&RenderShader, u32, u32) = draw_triangles_instanced;
                let _: fn(&RenderShader, u32, u32, f32) = draw_quads_instanced;
                let _: fn(&ComputeShader, u32) = dispatch;
                let _: fn(&ComputeShader, u32, u32) = dispatch_2d;
                let _: fn(&ComputeShader, u32, u32, u32) = dispatch_3d;
                let _: fn() = clear_depth;
                let _: fn() -> Texture = canvas_to_texture;
                let _: fn() -> Texture = canvas_to_texture_new;
                let _: fn(&Texture) = texture_to_canvas;

                // Value types & aliases
                let f1 = Float::new(1.0) + 2.0;
                let f2: Vec2 = Float2::new(1.0, 2.0).normalize();
                let f3: Vec3 = Float3::new(1.0, 0.0, 0.0).cross(Vec3::new(0.0, 1.0, 0.0));
                let f4: Vec4 = Float4::from((1.0, 2.0, 3.0, 4.0));
                let m2: Float2x2 = Matrix2::identity().transpose();
                let m3: Float3x3 = Matrix3::identity() * Matrix3::from(2.0);
                let m4: Float4x4 = Matrix4::identity();
                let _: f32 = f2.length() + f2.dot(f2) + f3.length() + f4.dot(f4);
                let _: Float2 = m2 * f2;
                let _: Float3 = m3 * f3;
                let _: Float4 = m4 * f4;

                let _ = UniformValue::from(1.0_f32);
                let _ = UniformValue::from([1.0_f32, 2.0]);
                let _ = UniformValue::from([1.0_f32, 2.0, 3.0]);
                let _ = UniformValue::from([1.0_f32, 2.0, 3.0, 4.0]);
                let _ = UniformValue::from(f1);
                let _ = UniformValue::from(f2);
                let _ = UniformValue::from(f3);
                let _ = UniformValue::from(f4);
                let _ = UniformValue::from(m2);
                let _ = UniformValue::from(m3);
                let _ = UniformValue::from(m4);

                fn assert_buf_elem<T: BufferElement>() {}
                assert_buf_elem::<Float>();
                assert_buf_elem::<Float2>();
                assert_buf_elem::<Float3>();
                assert_buf_elem::<Float4>();
                assert_buf_elem::<Matrix2>();
                assert_buf_elem::<Matrix3>();
                assert_buf_elem::<Matrix4>();

                let buf = Buffer::default();
                let _: u32 = buf.len();
                let _: bool = buf.is_empty();
                let _: fn(u32) -> Buffer = Buffer::new::<Float4>;
                let _: fn(&[Float4]) -> Buffer = Buffer::from_slice::<Float4>;
                let _: fn(&Buffer, &[Float4]) = Buffer::write::<Float4>;

                let tex = Texture::default().linear().nearest().repeat().clamp();
                let _: u32 = tex.width() + tex.height();
                let _: bool = tex.is_empty();
                let _: fn(u32, u32) -> Texture = Texture::new;
                let _: fn(&str) -> Texture = Texture::from_image;
                let _ = UniformValue::from(&tex);

                let mut ps = PixelShader::default().uniform("prev", &tex);
                ps.set("prev", &tex);
                let mut rs = RenderShader::default()
                    .uniform("tex", &tex)
                    .buffer("p", &buf)
                    .highlight(HighlightColor::Cyan);
                rs.set("tex", &tex);
                rs.set_buffer("p", &buf);
                let mut cs = ComputeShader::default()
                    .uniform("ro", &tex)
                    .buffer("a", &buf)
                    .buffer_read("b", &buf)
                    .texture("out_tex", &tex)
                    .texture_read("in_tex", &tex);
                cs.set("ro", &tex);
                cs.set_buffer("a", &buf);
                cs.set_texture("out_tex", &tex);
                let _: fn(u16, u64, GifMode) = save_gif;
                let _: fn(&str, u16, u64, GifMode) -> std::io::Result<()> = save_gif_to;
                let _: fn() -> bool = is_recording_gif;

                // Images
                let _: fn(&str, f32, f32) = image;
                let _: fn(&str, f32, f32, f32, f32) = image_size;

                // Math & random
                let _: fn(f32) -> f32 = sin;
                let _: fn(f32) -> f32 = cos;
                let _: fn(f32) -> f32 = tan;
                let _: fn(f32, f32, f32, f32, f32) -> f32 = map;
                let _: fn(f32) -> f32 = random;
                let _: fn() -> f32 = random_unit;
                let _: fn(f32) -> f32 = random_max;
                let _: fn(f32, f32) -> f32 = random_range;

                // List & verbs
                let mut items: List<i32> = list![1, 2, 3];
                items.add(4);
                let _: usize = items.size();
                items.remove_where(|x| *x == 2);
                let _: Option<&i32> = items.random_item();

                // Mixed Thing list
                struct DummyThing;
                impl Thing for DummyThing {
                    fn draw(&self) {}
                }
                let mut things: List<Box<dyn Thing>> = list![];
                things.add_thing(DummyThing);
                let _: fn(&mut List<Box<dyn Thing>>) = update_and_draw;
            }

            #[derive(Default)]
            struct ParitySketch;
            impl Sketch for ParitySketch {}

            mod macro_check {
                use super::*;
                sketch!(ParitySketch);
            }

            mod draw_only_macro_check {
                use super::*;
                fn draw() {}
                sketch!(fn draw);
            }
        }
    };
}

check_prelude_api!(native_prelude, hipparchia);
check_prelude_api!(wasm_prelude, hipparchia_sketch);

fn extract_prelude_idents(source: &str) -> std::collections::BTreeSet<String> {
    let start = source
        .find("pub mod prelude {")
        .expect("missing `pub mod prelude {`");
    let rest = &source[start + "pub mod prelude {".len()..];
    let mut depth = 1usize;
    let mut end = 0usize;
    for (i, ch) in rest.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    end = i;
                    break;
                }
            }
            _ => {}
        }
    }
    let body = &rest[..end];
    let mut out = std::collections::BTreeSet::new();
    for stmt in body.split(';') {
        let stmt = stmt.trim();
        let Some(after) = stmt.strip_prefix("pub use ") else {
            continue;
        };
        if after.ends_with("::*") {
            continue;
        }
        if let Some(brace_start) = after.find('{') {
            let brace_end = after.rfind('}').expect("unclosed brace in pub use");
            for item in after[brace_start + 1..brace_end].split(',') {
                let name = item.trim();
                if !name.is_empty() {
                    out.insert(name.to_string());
                }
            }
        } else if let Some(last) = after.rsplit("::").next() {
            let name = last.trim();
            if !name.is_empty() {
                out.insert(name.to_string());
            }
        }
    }
    out
}

#[test]
fn native_and_wasm_preludes_export_the_exact_same_names() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let native_src = std::fs::read_to_string(root.join("src/lib.rs")).unwrap();
    let core_src = std::fs::read_to_string(root.join("crates/hipparchia-core/src/lib.rs")).unwrap();
    let sketch_src =
        std::fs::read_to_string(root.join("crates/hipparchia-sketch/src/lib.rs")).unwrap();

    let mut native_exports = extract_prelude_idents(&core_src);
    native_exports.extend(extract_prelude_idents(&native_src));
    let sketch_exports = extract_prelude_idents(&sketch_src);

    assert_eq!(
        native_exports, sketch_exports,
        "hipparchia::prelude and hipparchia_sketch::prelude must export identical names"
    );
    assert_eq!(hipparchia::MAX_SIZE, hipparchia_sketch::MAX_SIZE);
    assert_eq!(hipparchia::GRAY_LEVELS, hipparchia_sketch::GRAY_LEVELS);
}
