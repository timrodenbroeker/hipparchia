use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, MutexGuard, OnceLock};

fn gpu_test_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

use hipparchia_core::prelude::*;
use hipparchia_core::renderer::{create_device, render_to_rgba, Renderer};
use hipparchia_core::{with_context, Context};
use hipparchia_host::{SketchError, SketchRunner};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn temp_test_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "hipparchia-host-test-{}-{}",
        name,
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Build `hipparchia-sketch` once as an rlib for `wasm32-unknown-unknown`.
fn hipparchia_sketch_rlib() -> &'static Path {
    static RLIB: OnceLock<PathBuf> = OnceLock::new();
    RLIB.get_or_init(|| {
        let dir = temp_test_dir("rlib");
        let out = dir.join("libhipparchia_sketch.rlib");
        let lib_rs = repo_root().join("crates/hipparchia-sketch/src/lib.rs");
        let output = Command::new("rustc")
            .args([
                "--edition",
                "2021",
                "--crate-type",
                "rlib",
                "--crate-name",
                "hipparchia_sketch",
                "--target",
                "wasm32-unknown-unknown",
            ])
            .arg(&lib_rs)
            .arg("-o")
            .arg(&out)
            .output()
            .expect("failed to invoke rustc for hipparchia-sketch");
        assert!(
            output.status.success(),
            "failed to compile hipparchia-sketch for wasm32-unknown-unknown:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        out
    })
    .as_path()
}

/// Compile a Rust sketch file against `hipparchia-sketch` for `wasm32-unknown-unknown`.
/// Passing `extern_name = "hipparchia"` compiles unmodified `examples/*.rs` files;
/// passing `extern_name = "hipparchia_sketch"` compiles files importing `hipparchia_sketch`.
fn compile_wasm_sketch(src_path: &Path, extern_name: &str, tag: &str) -> Vec<u8> {
    let dir = temp_test_dir(tag);
    let out = dir.join(format!("{tag}.wasm"));
    let rlib = hipparchia_sketch_rlib();
    let extern_arg = format!("{extern_name}={}", rlib.display());
    let output = Command::new("rustc")
        .args([
            "--edition",
            "2021",
            "--crate-type",
            "bin",
            "--target",
            "wasm32-unknown-unknown",
        ])
        .arg(src_path)
        .arg("--extern")
        .arg(&extern_arg)
        .arg("-o")
        .arg(&out)
        .output()
        .expect("failed to invoke rustc for sketch");
    assert!(
        output.status.success(),
        "failed to compile {} to wasm32:\n{}",
        src_path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(&out).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    bytes
}

fn compile_inline_wasm(code: &str, extern_name: &str, tag: &str) -> Vec<u8> {
    let dir = temp_test_dir(tag);
    let src = dir.join("main.rs");
    std::fs::write(&src, code).unwrap();
    let bytes = compile_wasm_sketch(&src, extern_name, &format!("{tag}-bin"));
    std::fs::remove_dir_all(&dir).ok();
    bytes
}

/// Render `frames` frames natively via `hipparchia_core` and return each RGBA8 frame.
fn render_native_frames<S: Sketch + 'static>(
    mut sketch: S,
    frames: u64,
) -> Vec<(u32, u32, Vec<u8>)> {
    let (device, queue) = create_device().expect("no GPU adapter");
    let mut h = Context::new(MAX_SIZE, MAX_SIZE);
    h.set_gif_io_enabled(false);
    h.set_gpu(device.clone(), queue.clone());
    with_context(&mut h, || sketch.setup());
    h.apply_pending_size();
    let (cw, ch) = h.canvas();
    let renderer = Renderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);

    let mut out = Vec::with_capacity(frames as usize);
    for _ in 0..frames {
        h.frame_count += 1;
        h.check_duration();
        with_context(&mut h, || sketch.draw());
        let (clear, fills, strokes, image_draws) = h.take_commands();
        let mut rgba = render_to_rgba(
            &device,
            &queue,
            &renderer,
            (cw, ch),
            clear,
            &fills,
            &strokes,
            &image_draws,
            h.images(),
        )
        .expect("native render failed");
        if let Some((algo, colors)) = h.dither_config() {
            hipparchia_core::dither::apply_with_offset(
                &mut rgba,
                cw,
                ch,
                algo,
                colors,
                h.dither_offset_config(),
            );
        }
        out.push((cw, ch, rgba));
    }
    out
}

// Native mirror of `examples/dither.rs`
struct NativeDitherDemo;
impl Sketch for NativeDitherDemo {
    fn setup(&mut self) {
        size(128, 128);
        zoom(4.0);
        dither(DitherAlgorithm::Floyd, 3);
        dur(30);
    }
    fn draw(&mut self) {
        no_stroke();
        for y in 0..height() {
            let level = map(y as f32, 0.0, height() as f32, 0.0, 127.0) as u8;
            fill(level);
            rect(0.0, y as f32, width() as f32, 1.0);
        }
        let x = map(frame_count() as f32, 1.0, 30.0, 10.0, 118.0);
        fill(127);
        circle(x, 64.0, 30.0);
    }
}

// Native mirror of `examples/dither_blue_noise.rs`
struct NativeDitherBlueNoiseDemo;
impl Sketch for NativeDitherBlueNoiseDemo {
    fn setup(&mut self) {
        size(128, 128);
        zoom(4.0);
        dither(DitherAlgorithm::BlueNoise, 3);
        dur(30);
    }
    fn draw(&mut self) {
        no_stroke();
        for y in 0..height() {
            let level = map(y as f32, 0.0, height() as f32, 0.0, 127.0) as u8;
            fill(level);
            rect(0.0, y as f32, width() as f32, 1.0);
        }
        let x = map(frame_count() as f32, 1.0, 30.0, 10.0, 118.0);
        fill(127);
        circle(x, 64.0, 30.0);
    }
}

// Native mirror of `examples/ref_image.rs`
struct NativeRefImage {
    img_path: String,
}
impl Sketch for NativeRefImage {
    fn setup(&mut self) {
        size(128, 128);
        dur(30);
    }
    fn draw(&mut self) {
        background(120);
        let x = map(frame_count() as f32, 1.0, 30.0, 0.0, width() as f32 - 64.0);
        image(&self.img_path, x, 32.0);
    }
}

// Native mirror of `examples/transform.rs`
struct NativeTransform;
impl Sketch for NativeTransform {
    fn setup(&mut self) {
        size(128, 128);
        dur(90);
    }
    fn draw(&mut self) {
        background(12);
        fill(100);
        stroke(127);

        push();
        translate(width() as f32 / 2.0, height() as f32 / 2.0);
        rotate(frame_count() as f32 * 0.05);
        rect(-20.0, -20.0, 40.0, 40.0);
        pop();

        push();
        translate(20.0 + (frame_count() as f32 * 0.8) % 88.0, 100.0);
        scale_uniform(0.5);
        rect(-15.0, -15.0, 30.0, 30.0);
        pop();
    }
}

#[test]
fn wasm_example_dither_matches_native_frames_and_gif() {
    let root = repo_root();
    let wasm = compile_wasm_sketch(&root.join("examples/dither.rs"), "hipparchia", "dither");
    let _gpu = gpu_test_lock();
    let mut runner = SketchRunner::new(&wasm, &root).expect("failed to load dither wasm");
    runner.setup().expect("setup failed");

    assert_eq!(runner.target_fps(), 15);
    assert_eq!(runner.zoom(), 4.0);
    assert_eq!(runner.duration(), Some(30));
    assert_eq!(runner.frame_count(), 0);

    let native_frames = render_native_frames(NativeDitherDemo, 10);
    for (idx, (nw, nh, nrgba)) in native_frames.iter().enumerate() {
        runner.step().expect("step failed");
        assert_eq!(runner.frame_count(), (idx + 1) as u64);
        let frame = runner.frame();
        assert_eq!((frame.width, frame.height), (*nw, *nh));
        assert_eq!(
            frame.rgba,
            nrgba.as_slice(),
            "dither frame {} differed",
            idx + 1
        );
    }

    // Export GIF via host and compare byte-for-byte with native run_headless
    let dir = temp_test_dir("dither-gif");
    let wasm_gif = dir.join("wasm.gif");
    let native_gif = dir.join("native.gif");
    runner
        .export_gif(&wasm_gif, 15, 10)
        .expect("wasm export_gif failed");
    hipparchia_core::run_headless(NativeDitherDemo, native_gif.to_str().unwrap(), 15, 10)
        .expect("native run_headless failed");

    let wasm_bytes = std::fs::read(&wasm_gif).unwrap();
    let native_bytes = std::fs::read(&native_gif).unwrap();
    assert_eq!(&wasm_bytes[0..6], b"GIF89a");
    assert_eq!(
        wasm_bytes, native_bytes,
        "dither GIF bytes differed between wasm and native"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn wasm_example_dither_blue_noise_matches_native_frames_and_gif() {
    let root = repo_root();
    let wasm = compile_wasm_sketch(
        &root.join("examples/dither_blue_noise.rs"),
        "hipparchia",
        "dither_blue_noise",
    );
    let _gpu = gpu_test_lock();
    let mut runner =
        SketchRunner::new(&wasm, &root).expect("failed to load dither_blue_noise wasm");
    runner.setup().expect("setup failed");

    let native_frames = render_native_frames(NativeDitherBlueNoiseDemo, 5);
    let mut prev_below: Option<Vec<u8>> = None;
    let below_start = 84 * 128 * 4;
    for (idx, (nw, nh, nrgba)) in native_frames.iter().enumerate() {
        runner.step().expect("step failed");
        let frame = runner.frame();
        assert_eq!((frame.width, frame.height), (*nw, *nh));
        assert_eq!(
            frame.rgba,
            nrgba.as_slice(),
            "dither_blue_noise frame {} differed",
            idx + 1
        );
        let below = frame.rgba[below_start..].to_vec();
        if let Some(prev) = &prev_below {
            assert_eq!(
                &below,
                prev,
                "dither_blue_noise static gradient flickered at frame {}",
                idx + 1
            );
        }
        prev_below = Some(below);
    }

    let dir = temp_test_dir("dither-blue-noise-gif");
    let wasm_gif = dir.join("wasm.gif");
    let native_gif = dir.join("native.gif");
    runner
        .export_gif(&wasm_gif, 15, 5)
        .expect("wasm export_gif failed");
    hipparchia_core::run_headless(
        NativeDitherBlueNoiseDemo,
        native_gif.to_str().unwrap(),
        15,
        5,
    )
    .expect("native run_headless failed");

    let wasm_bytes = std::fs::read(&wasm_gif).unwrap();
    let native_bytes = std::fs::read(&native_gif).unwrap();
    assert_eq!(&wasm_bytes[0..6], b"GIF89a");
    assert_eq!(
        wasm_bytes, native_bytes,
        "dither_blue_noise GIF bytes differed between wasm and native"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn wasm_host_dither_offset_locks_pattern_to_scrolling_content() {
    let dir = temp_test_dir("dither-offset-e2e");
    let src = dir.join("dither_offset_test.rs");
    std::fs::write(
        &src,
        r#"use hipparchia::prelude::*;

#[derive(Default)]
struct OffsetSketch;

impl Sketch for OffsetSketch {
    fn setup(&mut self) {
        size(64, 32);
        dither(DitherAlgorithm::BlueNoise, 3);
        dur(4);
    }
    fn draw(&mut self) {
        let shift = (frame_count() as i32 - 1) * 5;
        dither_offset(shift, 0);
        background(0);
        no_stroke();
        for x in 0..32 {
            let level = (20 + x * 3).min(127) as u8;
            fill(level);
            rect((4 + shift + x) as f32, 4.0, 1.0, 24.0);
        }
    }
}

sketch!(OffsetSketch);
"#,
    )
    .unwrap();

    let wasm = compile_wasm_sketch(&src, "hipparchia", "dither_offset_test");
    let _gpu = gpu_test_lock();
    let mut runner = SketchRunner::new(&wasm, &dir).expect("failed to load dither_offset wasm");
    runner.setup().expect("setup failed");

    runner.step().expect("step 1 failed");
    let frame1 = runner.frame().rgba.to_vec();
    runner.step().expect("step 2 failed");
    let frame2 = runner.frame().rgba.to_vec();
    runner.step().expect("step 3 failed");
    let frame3 = runner.frame().rgba.to_vec();

    // Box starts at x=4 in frame 1, x=9 in frame 2, x=14 in frame 3.
    // Every pixel of the scrolling box must keep the exact same dither dot.
    for y in 4..28usize {
        for x in 0..32usize {
            let i1 = (y * 64 + (4 + x)) * 4;
            let i2 = (y * 64 + (9 + x)) * 4;
            let i3 = (y * 64 + (14 + x)) * 4;
            assert_eq!(
                &frame1[i1..i1 + 4],
                &frame2[i2..i2 + 4],
                "wasm dither_offset frame 2 dot at ({x},{y}) drifted"
            );
            assert_eq!(
                &frame1[i1..i1 + 4],
                &frame3[i3..i3 + 4],
                "wasm dither_offset frame 3 dot at ({x},{y}) drifted"
            );
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn wasm_example_ref_image_matches_native_frames_and_gif() {
    let root = repo_root();
    let wasm = compile_wasm_sketch(
        &root.join("examples/ref_image.rs"),
        "hipparchia",
        "ref_image",
    );
    let _gpu = gpu_test_lock();

    let img_abs = root.join("examples/img/hipparchia.png");
    let native_frames = render_native_frames(
        NativeRefImage {
            img_path: img_abs.to_str().unwrap().to_string(),
        },
        8,
    );

    // 1) assets_dir = repo root (resolves "examples/img/hipparchia.png" directly)
    let mut runner = SketchRunner::new(&wasm, &root).expect("failed to load ref_image wasm");
    runner.setup().expect("setup failed");
    assert_eq!(runner.target_fps(), 15);
    for (idx, (nw, nh, nrgba)) in native_frames.iter().enumerate() {
        runner.step().expect("step failed");
        let frame = runner.frame();
        assert_eq!((frame.width, frame.height), (*nw, *nh));
        assert_eq!(
            frame.rgba,
            nrgba.as_slice(),
            "ref_image frame {} differed",
            idx + 1
        );
    }

    // 2) assets_dir = examples/img (resolves filename fallback safely inside assets_dir)
    let mut runner_img_dir =
        SketchRunner::new(&wasm, root.join("examples/img")).expect("failed to load wasm");
    runner_img_dir.setup().expect("setup failed");
    runner_img_dir.step().expect("step failed");
    assert_eq!(runner_img_dir.frame().rgba, native_frames[0].2.as_slice());

    // 3) Export GIF and compare byte-for-byte with native
    let dir = temp_test_dir("ref-image-gif");
    let wasm_gif = dir.join("wasm.gif");
    let native_gif = dir.join("native.gif");
    runner
        .export_gif(&wasm_gif, 15, 8)
        .expect("wasm export_gif failed");
    hipparchia_core::run_headless(
        NativeRefImage {
            img_path: img_abs.to_str().unwrap().to_string(),
        },
        native_gif.to_str().unwrap(),
        15,
        8,
    )
    .expect("native run_headless failed");

    assert_eq!(
        std::fs::read(&wasm_gif).unwrap(),
        std::fs::read(&native_gif).unwrap(),
        "ref_image GIF bytes differed between wasm and native"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn wasm_example_transform_matches_native_frames() {
    let root = repo_root();
    let wasm = compile_wasm_sketch(
        &root.join("examples/transform.rs"),
        "hipparchia",
        "transform",
    );
    let _gpu = gpu_test_lock();
    let mut runner = SketchRunner::new(&wasm, &root).expect("failed to load transform wasm");
    runner.setup().expect("setup failed");
    assert_eq!(runner.target_fps(), 30);

    let native_frames = render_native_frames(NativeTransform, 10);
    for (idx, (nw, nh, nrgba)) in native_frames.iter().enumerate() {
        runner.step().expect("step failed");
        let frame = runner.frame();
        assert_eq!((frame.width, frame.height), (*nw, *nh));
        assert_eq!(
            frame.rgba,
            nrgba.as_slice(),
            "transform frame {} differed",
            idx + 1
        );
    }
}

#[test]
fn wasm_direct_hipparchia_sketch_import_mouse_logs_and_random() {
    let code = r#"
use hipparchia_sketch::prelude::*;

#[derive(Default)]
struct Interactive;

impl Sketch for Interactive {
    fn setup(&mut self) {
        size(64, 64);
        zoom(2.0);
        log("setup ready");
    }

    fn draw(&mut self) {
        background(0);
        no_stroke();
        let _r = random_range(0.0, 10.0);
        if mouse_pressed() {
            highlight(HighlightColor::Red);
        } else {
            fill(127);
        }
        rect_mode(RectMode::Center);
        square(mouse_x(), mouse_y(), 16.0);
        if frame_count() == 1 {
            log(format!("frame={} size={}x{}", frame_count(), width(), height()));
        }
    }
}

sketch!(Interactive);
"#;
    let wasm = compile_inline_wasm(code, "hipparchia_sketch", "interactive");
    let _gpu = gpu_test_lock();
    let mut runner = SketchRunner::new(&wasm, repo_root()).expect("failed to load");
    runner.setup().expect("setup failed");

    assert_eq!(runner.zoom(), 2.0);
    assert_eq!(runner.target_fps(), hipparchia_host::DEFAULT_TARGET_FPS);

    runner.set_mouse(32.0, 32.0, true);
    runner.step().expect("step 1 failed");
    let frame = runner.frame();
    assert_eq!((frame.width, frame.height), (64, 64));
    // center pixel (32, 32) should be pure red #ff0000
    let idx = (32 * 64 + 32) * 4;
    assert_eq!(&frame.rgba[idx..idx + 4], &[255, 0, 0, 255]);
    // corner pixel (0, 0) should be black
    assert_eq!(&frame.rgba[0..4], &[0, 0, 0, 255]);

    let logs = runner.take_logs();
    assert_eq!(logs, vec!["setup ready", "frame=1 size=64x64"]);
}

#[test]
fn panic_in_setup_and_draw_returns_trap_without_crashing_host() {
    let panic_setup = r#"
use hipparchia_sketch::prelude::*;
#[derive(Default)]
struct BadSetup;
impl Sketch for BadSetup {
    fn setup(&mut self) {
        panic!("kaboom in setup");
    }
}
sketch!(BadSetup);
"#;
    let wasm = compile_inline_wasm(panic_setup, "hipparchia_sketch", "panic-setup");
    let _gpu = gpu_test_lock();
    let mut runner = SketchRunner::new(&wasm, repo_root()).expect("instantiate ok");
    let err = runner.setup().expect_err("setup should fail");
    match err {
        SketchError::Trap(msg) => assert!(
            msg.contains("kaboom in setup"),
            "expected panic message in trap, got: {msg}"
        ),
        other => panic!("expected SketchError::Trap, got: {other:?}"),
    }

    let panic_draw = r#"
use hipparchia_sketch::prelude::*;
#[derive(Default)]
struct BadDraw;
impl Sketch for BadDraw {
    fn draw(&mut self) {
        panic!("kaboom in draw");
    }
}
sketch!(BadDraw);
"#;
    let wasm = compile_inline_wasm(panic_draw, "hipparchia_sketch", "panic-draw");
    let mut runner = SketchRunner::new(&wasm, repo_root()).expect("instantiate ok");
    runner.setup().expect("setup ok");
    let err = runner.step().expect_err("step should fail");
    match err {
        SketchError::Trap(msg) => assert!(
            msg.contains("kaboom in draw"),
            "expected panic message in trap, got: {msg}"
        ),
        other => panic!("expected SketchError::Trap, got: {other:?}"),
    }
}

#[test]
fn runaway_loop_returns_out_of_fuel() {
    let infinite_draw = r#"
use hipparchia_sketch::prelude::*;
#[derive(Default)]
struct Hang;
impl Sketch for Hang {
    fn draw(&mut self) {
        let mut x: u64 = 0;
        loop {
            x = x.wrapping_add(1);
            std::hint::black_box(x);
        }
    }
}
sketch!(Hang);
"#;
    let wasm = compile_inline_wasm(infinite_draw, "hipparchia_sketch", "hang-draw");
    let _gpu = gpu_test_lock();
    let mut runner = SketchRunner::new(&wasm, repo_root()).expect("instantiate ok");
    runner.set_fuel_limit(1_000_000);
    runner.setup().expect("setup ok");
    let err = runner.step().expect_err("runaway draw should fail");
    assert!(
        matches!(err, SketchError::OutOfFuel),
        "expected OutOfFuel, got: {err:?}"
    );
}

#[test]
fn invalid_wasm_missing_exports_and_oob_guest_memory_fail_safely() {
    let _gpu = gpu_test_lock();
    // 1) Invalid wasm bytes
    let err = SketchRunner::new(b"not valid wasm", repo_root())
        .err()
        .expect("should fail");
    assert!(matches!(err, SketchError::Compile(_)));

    // 2) Valid wasm missing hp_setup / hp_draw
    let empty_wasm = wat::parse_str("(module)").unwrap();
    let err = SketchRunner::new(&empty_wasm, repo_root())
        .err()
        .expect("should fail");
    assert!(matches!(err, SketchError::MissingExport("hp_setup")));

    // 3) Guest passes out-of-bounds memory pointer to hp_println
    let oob_wasm = wat::parse_str(
        r#"
        (module
            (import "hipparchia" "hp_println" (func $println (param i32 i32)))
            (memory (export "memory") 1)
            (func (export "hp_setup"))
            (func (export "hp_draw")
                (call $println (i32.const 999999) (i32.const 16))
            )
        )
        "#,
    )
    .unwrap();
    let mut runner = SketchRunner::new(&oob_wasm, repo_root()).expect("instantiate ok");
    runner.setup().expect("setup ok");
    let err = runner.step().expect_err("oob pointer should trap");
    assert!(matches!(err, SketchError::Trap(_)));
}

#[test]
fn web_demo_sketches_run_in_native_host() {
    let _gpu = gpu_test_lock();
    let sketches_dir = repo_root().join("web/demo/sketches");
    let dump_dir = std::env::var_os("HIPPARCHIA_DUMP_NATIVE_FRAMES_DIR").map(PathBuf::from);
    if let Some(dir) = &dump_dir {
        std::fs::create_dir_all(dir).unwrap();
    }

    let cases: &[(&str, u64)] = &[
        ("circular_spiral", 7),
        ("dither", 15),
        ("ref_highlight", 1),
        ("invert_circle", 15),
        ("invert_circle", 95),
        ("ref_image", 15),
    ];

    for &(name, target_frame) in cases {
        let wasm_path = sketches_dir.join(format!("{name}.wasm"));
        let wasm_bytes = std::fs::read(&wasm_path)
            .unwrap_or_else(|e| panic!("missing web demo sketch {}: {e}", wasm_path.display()));
        let mut runner = SketchRunner::new(&wasm_bytes, repo_root())
            .unwrap_or_else(|e| panic!("native host failed to load {name}.wasm: {e}"));
        runner.setup().expect("setup ok");
        for _ in 0..target_frame {
            runner.step().expect("step ok");
        }
        let frame = runner.frame();
        assert_eq!((frame.width, frame.height), (128, 128), "{name}");
        assert_eq!(frame.rgba.len(), 128 * 128 * 4, "{name}");
        if let Some(dir) = &dump_dir {
            std::fs::write(dir.join(format!("{name}@{target_frame}.rgba")), frame.rgba).unwrap();
        }
    }
}

#[test]
fn reset_restarts_cleanly_from_frame_1_and_gif_export_records_exact_frames() {
    let _gpu = gpu_test_lock();
    let looping_sketch = r#"
use hipparchia::prelude::*;
#[derive(Default)]
struct LoopTest { acc: u8 }
impl Sketch for LoopTest {
    fn setup(&mut self) {
        size(16, 16);
        dur(3);
        save_gif(15, 3, GifMode::EveryFrame);
    }
    fn draw(&mut self) {
        self.acc = self.acc.saturating_add(20);
        background(self.acc);
    }
}
sketch!(LoopTest);
"#;
    let wasm = compile_inline_wasm(looping_sketch, "hipparchia", "loop-reset");
    let mut runner = SketchRunner::new(&wasm, repo_root()).expect("instantiate ok");
    runner.setup().expect("setup ok");

    runner.step().expect("frame 1");
    assert_eq!(runner.frame_count(), 1);
    assert!(!runner.should_exit());
    let first_pass_frame1 = runner.frame().rgba.to_vec();

    runner.step().expect("frame 2");
    assert_eq!(runner.frame_count(), 2);
    assert!(!runner.should_exit());

    runner.step().expect("frame 3");
    assert_eq!(runner.frame_count(), 3);
    assert!(runner.should_exit());
    let first_pass_frame3 = runner.frame().rgba.to_vec();
    assert_ne!(first_pass_frame1, first_pass_frame3);

    // Seamless reset from setup + frame 1
    runner.reset().expect("reset ok");
    runner.setup().expect("setup after reset");
    assert!(!runner.should_exit());
    assert_eq!(runner.frame_count(), 0);

    runner.step().expect("restarted frame 1");
    assert_eq!(runner.frame_count(), 1);
    assert!(!runner.should_exit());
    assert_eq!(
        runner.frame().rgba,
        first_pass_frame1.as_slice(),
        "frame 1 after reset must match initial frame 1"
    );

    // GIF export still records exactly 3 frames once
    let dir = temp_test_dir("loop-reset-gif");
    let gif_path = dir.join("out.gif");
    runner.export_gif(&gif_path, 15, 3).expect("export_gif ok");
    let file = std::fs::File::open(&gif_path).expect("open gif");
    let decoder =
        image::codecs::gif::GifDecoder::new(std::io::BufReader::new(file)).expect("decode gif");
    let frames = image::AnimationDecoder::into_frames(decoder)
        .collect_frames()
        .expect("collect frames");
    assert_eq!(frames.len(), 3, "GIF export must record exactly 3 frames");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn wasm_pixel_shader_example_and_mid_frame_uniforms_work() {
    let root = repo_root();
    let wasm = compile_wasm_sketch(
        &root.join("examples/pixel_shader.rs"),
        "hipparchia",
        "pixel_shader",
    );
    let _gpu = gpu_test_lock();
    let mut runner = SketchRunner::new(&wasm, &root).expect("load pixel_shader wasm");
    runner.setup().expect("setup ok");
    assert_eq!(runner.duration(), Some(60));
    assert_eq!(runner.target_fps(), 20);
    assert!(
        runner.take_logs().is_empty(),
        "valid pixel_shader example must not log shader errors"
    );

    runner.step().expect("frame 1");
    let frame1 = runner.frame().rgba.to_vec();
    assert_eq!(frame1.len(), 128 * 128 * 4);
    // Advance 10 frames and verify animation changes pixels
    for _ in 0..10 {
        runner.step().expect("step");
    }
    let frame11 = runner.frame().rgba.to_vec();
    assert_ne!(
        frame1, frame11,
        "pixel_shader example must animate across frames"
    );
    // Top-left border drawn after draw_shader (stroke(127) at (3,3)) must remain crisp white
    let border_px = (3 * 128 + 3) * 4;
    assert_eq!(&frame11[border_px..border_px + 4], &[255, 255, 255, 255]);
}

#[test]
fn wasm_pixel_shader_uniforms_and_broken_shader_error_reporting() {
    let valid_code = r##"
use hipparchia::prelude::*;

#[derive(Default)]
struct ShaderUniformTest {
    shader: PixelShader,
}

impl Sketch for ShaderUniformTest {
    fn setup(&mut self) {
        size(32, 32);
        dur(4);
        self.shader = PixelShader::new(r#"
            fn shade(uv: vec2f, color: vec4f) -> vec4f {
                let v = clamp(color.r * u.gain + u.bias.x, 0.0, 1.0);
                return vec4f(v, v, v, 1.0);
            }
        "#)
        .uniform("gain", 0.5)
        .uniform("bias", [0.0, 0.0]);
    }

    fn draw(&mut self) {
        background(0);
        no_stroke();
        fill(127);
        rect(0.0, 0.0, 16.0, 32.0);
        self.shader.set("bias", [0.25, 0.0]);
        draw_shader(&self.shader);
        // White square on top after draw_shader
        fill(127);
        rect(20.0, 4.0, 8.0, 8.0);
    }
}

sketch!(ShaderUniformTest);
"##;
    let wasm = compile_inline_wasm(valid_code, "hipparchia", "shader-uniforms");
    let _gpu = gpu_test_lock();
    let mut runner = SketchRunner::new(&wasm, repo_root()).expect("load ok");
    runner.setup().expect("setup ok");
    assert!(runner.take_logs().is_empty());
    runner.step().expect("step ok");
    let frame = runner.frame();
    // Left half: 1.0 * 0.5 + 0.25 = 0.75 (~191 gray)
    let left = (16 * 32 + 4) * 4;
    assert!((frame.rgba[left] as i32 - 191).abs() <= 2);
    // Right half (outside overlay): 0.0 * 0.5 + 0.25 = 0.25 (~64 gray)
    let right = (24 * 32 + 24) * 4;
    assert!((frame.rgba[right] as i32 - 64).abs() <= 2);
    // Overlay drawn after shader: crisp white 255
    let overlay = (8 * 32 + 24) * 4;
    assert_eq!(&frame.rgba[overlay..overlay + 4], &[255, 255, 255, 255]);

    // Broken WGSL shader: must not trap, must log error ONCE with user-relative line number
    let broken_code = r#"
use hipparchia::prelude::*;

#[derive(Default)]
struct BrokenShader {
    shader: PixelShader,
}

impl Sketch for BrokenShader {
    fn setup(&mut self) {
        size(16, 16);
        self.shader = PixelShader::new("fn shade(uv: vec2f, color: vec4f) -> vec4f {\n    return unknown_ident;\n}\n");
    }

    fn draw(&mut self) {
        background(100);
        draw_shader(&self.shader);
    }
}

sketch!(BrokenShader);
"#;
    let broken_wasm = compile_inline_wasm(broken_code, "hipparchia", "broken-shader");
    let mut runner = SketchRunner::new(&broken_wasm, repo_root()).expect("load broken ok");
    runner
        .setup()
        .expect("setup must not crash on invalid WGSL");
    let setup_logs = runner.take_logs();
    assert_eq!(
        setup_logs.len(),
        1,
        "expected 1 shader error log: {setup_logs:?}"
    );
    assert!(
        setup_logs[0].contains("line 2"),
        "expected user-relative line 2 in error: {}",
        setup_logs[0]
    );
    runner.step().expect("step 1 must not crash");
    runner.step().expect("step 2 must not crash");
    assert!(
        runner.take_logs().is_empty(),
        "broken shader error must not repeat on subsequent frames"
    );
    // Canvas preserved at background(100) (~201)
    assert!((runner.frame().rgba[0] as i32 - 201).abs() <= 1);
}

#[test]
fn wasm_host_gpu_dither_preserves_highlight_in_preview_and_gif() {
    for (tag, algo_src) in [
        ("hl-dither-floyd", "DitherAlgorithm::Floyd"),
        ("hl-dither-bayer", "DitherAlgorithm::Bayer"),
        ("hl-dither-blue-noise", "DitherAlgorithm::BlueNoise"),
    ] {
        let code = format!(
            r#"
use hipparchia::prelude::*;

#[derive(Default)]
struct HlDither;

impl Sketch for HlDither {{
    fn setup(&mut self) {{
        size(32, 32);
        dither({algo_src}, 2);
        dur(2);
    }}

    fn draw(&mut self) {{
        no_stroke();
        for y in 0..height() {{
            let level = map(y as f32, 0.0, height() as f32, 0.0, 127.0) as u8;
            fill(level);
            rect(0.0, y as f32, width() as f32, 1.0);
        }}
        highlight(HighlightColor::Green);
        rect(8.0, 8.0, 16.0, 16.0);
    }}
}}

sketch!(HlDither);
"#
        );
        let wasm = compile_inline_wasm(&code, "hipparchia", tag);
        let _gpu = gpu_test_lock();
        let mut runner = SketchRunner::new(&wasm, repo_root()).expect("load ok");
        runner.setup().expect("setup ok");
        runner.step().expect("step ok");
        let frame = runner.frame();
        let center = (16 * 32 + 16) * 4;
        assert_eq!(
            &frame.rgba[center..center + 4],
            &[0, 255, 0, 255],
            "{tag}: highlight center must stay pure green in preview"
        );
        // Export GIF and verify decoded frame also keeps green highlight
        let dir = temp_test_dir(tag);
        let gif_path = dir.join("out.gif");
        runner.export_gif(&gif_path, 15, 2).expect("export_gif ok");
        let file = std::fs::File::open(&gif_path).expect("open gif");
        let decoder =
            image::codecs::gif::GifDecoder::new(std::io::BufReader::new(file)).expect("decode gif");
        let frames = image::AnimationDecoder::into_frames(decoder)
            .collect_frames()
            .expect("collect frames");
        assert_eq!(frames.len(), 2);
        let px = frames[0].buffer().get_pixel(16, 16);
        assert_eq!(
            px.0,
            [0, 255, 0, 255],
            "{tag}: highlight center must stay pure green in exported GIF"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[test]
fn mouse_reapplied_after_reset_is_visible_on_frame_1() {
    let code = r#"
use hipparchia::prelude::*;

#[derive(Default)]
struct CursorEcho;

impl Sketch for CursorEcho {
    fn setup(&mut self) {
        size(32, 32);
        dur(2);
        log(format!("setup={:.1},{:.1},{}", mouse_x(), mouse_y(), mouse_pressed()));
    }

    fn draw(&mut self) {
        background(0);
        no_stroke();
        fill(127);
        circle(mouse_x(), mouse_y(), 5.0);
        log(format!("f{}={:.1},{:.1},{}", frame_count(), mouse_x(), mouse_y(), mouse_pressed()));
    }
}

sketch!(CursorEcho);
"#;
    let wasm = compile_inline_wasm(code, "hipparchia", "mouse-reset");
    let _gpu = gpu_test_lock();
    let mut runner = SketchRunner::new(&wasm, repo_root()).expect("load ok");
    runner.setup().expect("setup ok");

    // Simulate UI remembering the pointer at (20.5, 11.5) while pressed, then reaching dur(2).
    let remembered = (20.5_f32, 11.5_f32);
    runner.set_mouse(remembered.0, remembered.1, true);
    runner.step().expect("frame 1");
    runner.step().expect("frame 2");
    assert!(runner.should_exit());
    let _ = runner.take_logs();

    // Restart with the button released on the UI side: reset, re-apply remembered mouse
    // before setup/step, and verify both setup and frame 1 see (20.5, 11.5) and pressed=false.
    runner.reset().expect("reset ok");
    runner.set_mouse(remembered.0, remembered.1, false);
    runner.setup().expect("setup after reset");
    runner.set_mouse(remembered.0, remembered.1, false);
    runner.step().expect("frame 1 after reset");

    let logs = runner.take_logs();
    assert_eq!(
        logs,
        vec!["setup=20.5,11.5,false", "f1=20.5,11.5,false"],
        "restarted sketch must read remembered mouse position and live pressed state on frame 1"
    );
    let frame = runner.frame();
    let hit = (11 * 32 + 20) * 4;
    assert_eq!(&frame.rgba[hit..hit + 4], &[255, 255, 255, 255]);
    assert_eq!(&frame.rgba[0..4], &[0, 0, 0, 255]);
}

#[test]
fn render_shader_runs_through_wasm_host_reset_and_gif_export() {
    let code = r##"
use hipparchia::prelude::*;

#[derive(Default)]
struct RenderDemo {
    quad: RenderShader,
    pts: RenderShader,
}

impl Sketch for RenderDemo {
    fn setup(&mut self) {
        size(32, 32);
        dur(2);

        self.quad = RenderShader::new(
            r#"
            struct Varyings {
                bright: f32,
            }
            fn vertex(index: u32, instance: u32) -> Vertex {
                var corners = array<vec2f, 6>(
                    vec2f(4.0, 4.0), vec2f(14.0, 4.0), vec2f(14.0, 14.0),
                    vec2f(4.0, 4.0), vec2f(14.0, 14.0), vec2f(4.0, 14.0),
                );
                return Vertex(corners[index], Varyings(u.level));
            }
            fn fragment(v: Varyings) -> vec4f {
                return vec4f(vec3f(v.bright), 1.0);
            }
            "#,
        )
        .uniform("level", 1.0);

        self.pts = RenderShader::new(
            r#"
            fn vertex(index: u32, instance: u32) -> Vertex {
                return Vertex(vec2f(20.5 + f32(instance) * 2.0, 20.5));
            }
            fn fragment() -> vec4f {
                return vec4f(1.0, 1.0, 1.0, 1.0);
            }
            "#,
        );
    }

    fn draw(&mut self) {
        background(0);
        self.quad.set("level", if frame_count() == 1 { 1.0 } else { 0.5 });
        draw_triangles(&self.quad, 6);
        draw_points_instanced(&self.pts, 1, 3);
    }
}

sketch!(RenderDemo);
"##;
    let wasm = compile_inline_wasm(code, "hipparchia", "render-shader-e2e");
    let _gpu = gpu_test_lock();
    let mut runner = SketchRunner::new(&wasm, repo_root()).expect("load ok");
    runner.setup().expect("setup ok");
    assert!(
        runner.take_logs().is_empty(),
        "valid RenderShader should log no errors"
    );

    runner.step().expect("frame 1");
    let f1 = runner.frame();
    let px = |rgba: &[u8], x: usize, y: usize| -> [u8; 4] {
        let i = (y * 32 + x) * 4;
        [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
    };
    assert_eq!(px(f1.rgba, 9, 9), [255, 255, 255, 255]);
    assert_eq!(px(f1.rgba, 20, 20), [255, 255, 255, 255]);
    assert_eq!(px(f1.rgba, 22, 20), [255, 255, 255, 255]);
    assert_eq!(px(f1.rgba, 24, 20), [255, 255, 255, 255]);
    assert_eq!(px(f1.rgba, 0, 0), [0, 0, 0, 255]);

    runner.step().expect("frame 2");
    let f2 = runner.frame();
    let q2 = px(f2.rgba, 9, 9);
    assert!(
        (q2[0] as i32 - 128).abs() <= 2,
        "frame 2 uniform level=0.5 expected ~128, got {q2:?}"
    );

    // Export GIF and verify frame 1 matches white quad
    let dir = temp_test_dir("render-shader-gif");
    let gif_path = dir.join("out.gif");
    runner.export_gif(&gif_path, 15, 2).expect("export_gif ok");
    let file = std::fs::File::open(&gif_path).expect("open gif");
    let decoder =
        image::codecs::gif::GifDecoder::new(std::io::BufReader::new(file)).expect("decode gif");
    let frames = image::AnimationDecoder::into_frames(decoder)
        .collect_frames()
        .expect("collect frames");
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].buffer().get_pixel(9, 9).0, [255, 255, 255, 255]);
    std::fs::remove_dir_all(&dir).ok();

    // Reset clears caches and runs cleanly again
    runner.reset().expect("reset ok");
    runner.setup().expect("setup after reset");
    runner.step().expect("frame 1 after reset");
    assert_eq!(px(runner.frame().rgba, 9, 9), [255, 255, 255, 255]);
}

#[test]
fn wasm_compute_buffer_reset_and_gif_export_isolation() {
    let code = r##"
use hipparchia::prelude::*;

#[derive(Default)]
struct CounterCompute {
    state: Buffer,
    init: ComputeShader,
    step: ComputeShader,
    render: RenderShader,
}

impl Sketch for CounterCompute {
    fn setup(&mut self) {
        size(16, 16);
        self.state = Buffer::new::<Float>(1);
        self.init = ComputeShader::new(
            r#"
            fn main(id: vec3u) {
                state[0] = 0.0;
            }
            "#,
        )
        .buffer("state", &self.state);
        self.step = ComputeShader::new(
            r#"
            fn main(id: vec3u) {
                state[0] = state[0] + 1.0;
            }
            "#,
        )
        .buffer("state", &self.state);
        self.render = RenderShader::new(
            r#"
            fn vertex(index: u32, instance: u32) -> Vertex {
                return Vertex(vec2f(8.0, 8.0));
            }
            fn fragment() -> vec4f {
                let g = clamp(state[0] / 10.0, 0.0, 1.0);
                return vec4f(vec3f(g), 1.0);
            }
            "#,
        )
        .buffer("state", &self.state);
        dispatch(&self.init, 1);
    }

    fn draw(&mut self) {
        background(0);
        dispatch(&self.step, 1);
        draw_quads(&self.render, 1, 8.0);
    }
}

sketch!(CounterCompute);
"##;

    let wasm = compile_inline_wasm(code, "hipparchia", "compute-buffer-isolation");
    let _gpu = gpu_test_lock();
    let mut runner = SketchRunner::new(&wasm, repo_root()).expect("load ok");
    runner.setup().expect("setup ok");
    assert!(runner.take_logs().is_empty());

    let center_r = |rgba: &[u8]| -> u8 { rgba[(8 * 16 + 8) * 4] };

    // Step live preview 5 times -> state[0] == 5.0 -> ~0.5 -> ~128
    for _ in 0..5 {
        runner.step().expect("step ok");
    }
    let live_f5 = center_r(runner.frame().rgba);
    assert!(
        (live_f5 as i32 - 128).abs() <= 4,
        "live frame 5 expected ~128, got {live_f5}"
    );

    // Export a 3-frame GIF (runs in its own isolated Context with its own GPU buffers)
    let dir = temp_test_dir("compute-isolation-gif");
    let gif_path = dir.join("out.gif");
    runner.export_gif(&gif_path, 15, 3).expect("export_gif ok");
    let file = std::fs::File::open(&gif_path).expect("open gif");
    let decoder =
        image::codecs::gif::GifDecoder::new(std::io::BufReader::new(file)).expect("decode gif");
    let frames = image::AnimationDecoder::into_frames(decoder)
        .collect_frames()
        .expect("collect frames");
    assert_eq!(frames.len(), 3);
    // Export frame 1 must start at state[0] == 1.0 (~26), NOT 6.0!
    let exp_f1 = frames[0].buffer().get_pixel(8, 8).0[0];
    assert!(
        (exp_f1 as i32 - 26).abs() <= 4,
        "export frame 1 expected ~26, got {exp_f1}"
    );
    std::fs::remove_dir_all(&dir).ok();

    // Live preview step 6 MUST continue from state[0] == 5 -> 6 (~153), untouched by export_gif!
    runner.step().expect("step 6 ok");
    let live_f6 = center_r(runner.frame().rgba);
    assert!(
        (live_f6 as i32 - 153).abs() <= 4,
        "live frame 6 must remain isolated from export_gif (expected ~153, got {live_f6})"
    );

    // Reset must drop old GPU buffers and restart cleanly at state[0] == 1 (~26)
    runner.reset().expect("reset ok");
    runner.setup().expect("setup after reset");
    runner.step().expect("frame 1 after reset");
    let reset_f1 = center_r(runner.frame().rgba);
    assert!(
        (reset_f1 as i32 - 26).abs() <= 4,
        "frame 1 after reset expected ~26, got {reset_f1}"
    );
}

#[test]
fn wasm_example_compute_particles_runs_cleanly() {
    let root = repo_root();
    let wasm = compile_wasm_sketch(
        &root.join("examples/compute_particles.rs"),
        "hipparchia",
        "compute-particles",
    );
    let _gpu = gpu_test_lock();
    let mut runner = SketchRunner::new(&wasm, &root).expect("load compute_particles");
    runner.setup().expect("setup ok");
    assert!(
        runner.take_logs().is_empty(),
        "compute_particles should have zero shader/buffer errors"
    );

    runner.step().expect("frame 1 ok");
    let f1 = runner.frame().rgba.to_vec();
    // Should contain bright particle pixels above background gray(6) (~12)
    assert!(
        f1.as_chunks::<4>().0.iter().any(|px| px[0] > 50),
        "compute_particles frame 1 should render visible particles"
    );
    runner.step().expect("frame 2 ok");
    assert_ne!(
        f1,
        runner.frame().rgba,
        "particles should move between frame 1 and frame 2"
    );
}

#[test]
fn wasm_texture_reset_and_gif_export_isolation() {
    let code = r##"
use hipparchia::prelude::*;

#[derive(Default)]
struct TextureCounter {
    tex: Texture,
    step: ComputeShader,
}

impl Sketch for TextureCounter {
    fn setup(&mut self) {
        size(16, 16);
        self.tex = Texture::new(16, 16);
        self.step = ComputeShader::new(
            r#"
            fn main(id: vec3u) {
                let prev = tex_load(tex, id.xy);
                let next = clamp(tex_gray(prev) + 0.1, 0.0, 1.0);
                write_tex(id.xy, next, false);
            }
            "#,
        )
        .texture("tex", &self.tex);
    }

    fn draw(&mut self) {
        background(0);
        dispatch_2d(&self.step, 16, 16);
        texture_to_canvas(&self.tex);
    }
}

sketch!(TextureCounter);
"##;

    let wasm = compile_inline_wasm(code, "hipparchia", "texture-isolation");
    let _gpu = gpu_test_lock();
    let mut runner = SketchRunner::new(&wasm, repo_root()).expect("load ok");
    runner.setup().expect("setup ok");
    assert!(runner.take_logs().is_empty());

    let center_r = |rgba: &[u8]| -> u8 { rgba[(8 * 16 + 8) * 4] };

    // Step live preview 4 times -> ~0.4 -> ~102
    for _ in 0..4 {
        runner.step().expect("step ok");
    }
    let live_f4 = center_r(runner.frame().rgba);
    assert!(
        (live_f4 as i32 - 102).abs() <= 6,
        "live frame 4 expected ~102, got {live_f4}"
    );

    // Export a 2-frame GIF (isolated Context + fresh GPU textures)
    let dir = temp_test_dir("texture-isolation-gif");
    let gif_path = dir.join("out.gif");
    runner.export_gif(&gif_path, 15, 2).expect("export_gif ok");
    let file = std::fs::File::open(&gif_path).expect("open gif");
    let decoder =
        image::codecs::gif::GifDecoder::new(std::io::BufReader::new(file)).expect("decode gif");
    let frames = image::AnimationDecoder::into_frames(decoder)
        .collect_frames()
        .expect("collect frames");
    assert_eq!(frames.len(), 2);
    // Export frame 1 must start cleanly at 0.1 (~26), NOT 0.5!
    let exp_f1 = frames[0].buffer().get_pixel(8, 8).0[0];
    assert!(
        (exp_f1 as i32 - 26).abs() <= 4,
        "export frame 1 expected ~26, got {exp_f1}"
    );
    std::fs::remove_dir_all(&dir).ok();

    // Live preview step 5 must continue cleanly from ~0.4 -> ~0.5 (~128)
    runner.step().expect("step 5 ok");
    let live_f5 = center_r(runner.frame().rgba);
    assert!(
        (live_f5 as i32 - 128).abs() <= 6,
        "live frame 5 must remain isolated from export_gif (expected ~128, got {live_f5})"
    );

    // Reset frees old textures and restarts cleanly at 0.1 (~26)
    runner.reset().expect("reset ok");
    runner.setup().expect("setup after reset");
    runner.step().expect("frame 1 after reset");
    let reset_f1 = center_r(runner.frame().rgba);
    assert!(
        (reset_f1 as i32 - 26).abs() <= 4,
        "frame 1 after reset expected ~26, got {reset_f1}"
    );
}

#[test]
fn wasm_examples_spinning_cube_and_feedback_trails_run_cleanly() {
    let root = repo_root();
    let cube_wasm = compile_wasm_sketch(
        &root.join("examples/spinning_cube.rs"),
        "hipparchia",
        "spinning-cube",
    );
    let trails_wasm = compile_wasm_sketch(
        &root.join("examples/feedback_trails.rs"),
        "hipparchia",
        "feedback-trails",
    );
    let _gpu = gpu_test_lock();

    // Spinning cube (3D clip-space + depth + Matrix4 uniforms)
    let mut cube = SketchRunner::new(&cube_wasm, &root).expect("load spinning_cube");
    cube.setup().expect("cube setup ok");
    assert!(
        cube.take_logs().is_empty(),
        "spinning_cube had unexpected logs"
    );
    cube.step().expect("cube frame 1 ok");
    let c1 = cube.frame().rgba.to_vec();
    assert!(
        c1.as_chunks::<4>().0.iter().any(|px| px[0] > 80),
        "spinning_cube frame 1 should render bright cube pixels"
    );
    for _ in 0..5 {
        cube.step().expect("cube step ok");
    }
    assert_ne!(
        c1,
        cube.frame().rgba,
        "spinning_cube must rotate across frames"
    );

    // Feedback trails (canvas_to_texture + PixelShader + ComputeShader + texture_to_canvas)
    let mut trails = SketchRunner::new(&trails_wasm, &root).expect("load feedback_trails");
    trails.setup().expect("trails setup ok");
    assert!(
        trails.take_logs().is_empty(),
        "feedback_trails had unexpected logs"
    );
    trails.step().expect("trails frame 1 ok");
    let t1 = trails.frame().rgba.to_vec();
    // Should contain Cyan highlight pixels (#00ffff)
    assert!(
        t1.as_chunks::<4>()
            .0
            .iter()
            .any(|px| px == &[0, 255, 255, 255]),
        "feedback_trails frame 1 should render Cyan highlight head"
    );
    for _ in 0..4 {
        trails.step().expect("trails step ok");
    }
    assert_ne!(
        t1,
        trails.frame().rgba,
        "feedback_trails must evolve across frames"
    );
}

#[test]
fn wasm_sketch_dither_for_mixes_ordered_off_and_global_floyd() {
    let sketch_src = r#"
use hipparchia::prelude::*;

#[derive(Default)]
struct DitherForWasm;

impl Sketch for DitherForWasm {
    fn setup(&mut self) {
        size(32, 16);
        dither(DitherAlgorithm::Floyd, 2);
        // Floyd is rejected in dither_for with a one-time diagnostic.
        dither_for(DitherAlgorithm::Floyd, 3);
    }

    fn draw(&mut self) {
        background(64);
        no_stroke();
        dither_for(DitherAlgorithm::Bayer, 2);
        fill(64);
        rect(0.0, 0.0, 12.0, 16.0);

        no_dither_for();
        fill(64);
        rect(12.0, 0.0, 10.0, 16.0);

        dither_for_reset();
        fill(64);
        rect(22.0, 0.0, 10.0, 16.0);
    }
}

sketch!(DitherForWasm);
"#;
    let dir =
        std::env::temp_dir().join(format!("hipparchia-wasm-dither-for-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src_path = dir.join("dither_for_wasm.rs");
    std::fs::write(&src_path, sketch_src).unwrap();
    let wasm = compile_wasm_sketch(&src_path, "hipparchia", "dither-for-wasm");
    std::fs::remove_dir_all(&dir).ok();

    let _gpu = gpu_test_lock();
    let mut runner = SketchRunner::new(&wasm, repo_root()).expect("load dither_for_wasm");
    runner.setup().expect("setup ok");
    let logs = runner.take_logs();
    assert!(
        logs.iter()
            .any(|l| l.contains("Floyd") && l.contains("global-only")),
        "expected Floyd diagnostic from dither_for, got {logs:?}"
    );
    runner.step().expect("frame 1 ok");
    let f1 = runner.frame().rgba.to_vec();
    let expected_64 = ((64.0_f32 / 127.0) * 255.0 + 0.5).floor() as u8;
    // Left Bayer(2) pixel is binary 0 or 255
    let left = f1[(8 * 32 + 6) * 4];
    assert!(
        left == 0 || left == 255,
        "expected binary Bayer(2), got {left}"
    );
    // Middle Off pixel keeps full 128-gray value
    let mid = f1[(8 * 32 + 16) * 4];
    assert_eq!(mid, expected_64, "Off region should keep full gray");
    // Right Untagged pixel uses global Floyd(2) -> binary 0 or 255
    let right = f1[(8 * 32 + 26) * 4];
    assert!(
        right == 0 || right == 255,
        "expected binary Floyd(2), got {right}"
    );
}
