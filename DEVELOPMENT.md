# Development

For working on the framework itself — not needed for writing sketches. (The
user-facing docs live at https://timrodenbroeker.github.io/hipparchia/ .)

## Project structure

```
├── Cargo.toml                  # Cargo workspace + `hipparchia` native window crate
├── src/
│   ├── lib.rs                  # re-exports hipparchia-core + run() (window)
│   ├── app.rs                  # sketch window: winit event loop + live WebGPU surface
│   └── blit.rs                 # nearest-neighbor window blit for zoom preview
├── crates/
│   ├── hipparchia-core/        # window-free core: Context, shapes, transform, image, dither, GIF, offscreen wgpu renderer
│   ├── hipparchia-sketch/      # wasm32-unknown-unknown guest SDK (same user-facing API, extern "C" imports)
│   ├── hipparchia-host/        # wasmtime host runtime (SketchRunner, fuel-bounded execution, assets_dir images, GIF export)
│   └── hipparchia-editor/      # desktop egui editor with side-by-side code editing and live wasm preview
├── examples/
│   ├── *.rs                    # the example sketches (see https://timrodenbroeker.github.io/hipparchia/examples/)
│   └── ref_*.rs                # one demo sketch per reference entry (see https://timrodenbroeker.github.io/hipparchia/reference/)
└── docs/                       # the Hugo website (deployed to GitHub Pages)
```

The `Context` API lives in `crates/hipparchia-core/src/` split by category into
one `impl Context` block per module; the `Context` struct itself (all fields)
lives only in `crates/hipparchia-core/src/context.rs`. Sketches import
everything they need with `use hipparchia::prelude::*;`.

## Workspace crates

- **`hipparchia-core`** — window-free core (`Context`, drawing commands,
  offscreen WebGPU rasterization, dithering, GIF recording; no `winit`).
- **`hipparchia`** — user-facing native crate built on `hipparchia-core`
  (`run()` window runner + `run_headless()`). `cargo run --example <name>`
  works unchanged from the repo root.
- **`hipparchia-sketch`** — guest SDK for `wasm32-unknown-unknown` with the
  same user-facing API (`Sketch`, `sketch!`, `run()`, `prelude`, plain drawing
  functions). Its plain functions call `extern "C"` imports from wasm module
  `"hipparchia"`, and `run()` registers the sketch for exported `hp_setup()` /
  `hp_draw()`.
- **`hipparchia-host`** — Wasmtime host (`SketchRunner`, `Frame`, `SketchError`)
  linking `"hipparchia"` imports to `hipparchia-core`, with fuel-bounded
  execution, sandboxed `assets_dir` image loading, and GIF export.
- **`hipparchia-editor`** — desktop `eframe`/`egui` editor with side-by-side
  code editing and live `wasm32-unknown-unknown` sketch reload powered by
  `hipparchia-host`.

## Running the editor

Requires the `wasm32-unknown-unknown` Rust target (`rustup target add wasm32-unknown-unknown`):

```bash
cargo run -p hipparchia-editor
cargo run -p hipparchia-editor -- examples/dither.rs
```

When launched from this workspace, generated per-sketch builds compile against
the local `crates/hipparchia-sketch` crate automatically.

## Adding a sketch

Sketches are plain Rust files in `examples/`. Cargo autodiscovers
`examples/*.rs`, so no `Cargo.toml` registration is needed. Two naming
conventions apply:

- **`examples/ref_<name>.rs`** — minimal 128×128 demo sketch for the reference
  page `docs/content/reference/<name>.md` (loaded automatically by
  `docs/layouts/reference/single.html`). To add one: create
  `examples/ref_<name>.rs` (`size(128, 128)`, `dur(30)`,
  `save_gif(15, 30, GifMode::EveryFrame)`), render and commit its GIF to
  `docs/static/gifs/ref/<name>.gif`, and set
  `example_gif: "/gifs/ref/<name>.gif"` in the reference page's front matter.
- **`examples/<name>.rs`** — larger standalone demos listed under **Examples**
  on the docs site. To add one: create `examples/<name>.rs`, render and commit
  its GIF to `docs/static/gifs/<name>.gif`, and add a page in
  `docs/content/examples/<name>.md` pointing to both.

Run any sketch with `cargo run --example <name>`.

## Adding a command

1. Pick the category module (e.g. `shapes.rs` for a new shape) and add a
   method in an `impl Context` block — fields go into the `Context` struct in
   `context.rs`, and expose the plain function wrapper in `api.rs` and in
   `crates/hipparchia-sketch/src/lib.rs`.
2. Re-export the function/enum at the crate root and in `prelude` (`lib.rs`)
   in both `hipparchia-core`/`hipparchia` and `hipparchia-sketch` (enforced by
   `tests/prelude_parity.rs`).
3. Add unit tests in the module (`#[cfg(test)]`) and, if it renders, a
   `ref_<name>.rs` demo sketch + GIF (see the reference on the website).
4. Add a page in `docs/content/reference/<name>.md` (front matter: `title`,
   `description`, `category`, optional `arguments` list and `example_gif`).

## How it works

`hipparchia::run()` opens a winit window (logical size = `canvas * zoom`, so
HiDPI displays keep sharp pixels), creates a wgpu surface, calls `setup()`
once and then `draw()` once per frame. The draw calls land as vertices (pixel
coordinates + gray level) in a buffer; a WGSL shader converts them to clip
space via a resolution uniform (y axis pointing down). Each frame is rendered
at the canvas size into an offscreen RGBA8 texture; the window shows that
texture scaled by `zoom` (nearest-neighbor blit), and an active `save_gif`
recording reads the same texture back and appends it as a GIF frame (NeuQuant
palette). Gray level `g` is rendered as intensity `g / 127`. `dither()` runs
on the GPU (Bayer and BlueNoise as fragment passes, Floyd-Steinberg as a compute
pass) using the renderer's highlight mask before the window blit and GIF readback,
with a byte-identical CPU fallback when WebGPU is unavailable.

`hipparchia::run_headless(sketch, path, fps, frames)` runs the same pipeline
without a window — used by the automated tests and for CI.

## Tests

```bash
cargo test --workspace                                       # all unit, headless, and wasm e2e tests
cargo build -p hipparchia-sketch --target wasm32-unknown-unknown
```

## Docs website

The docs are a Hugo site in `docs/`, deployed to GitHub Pages on every push
to `main` (`.github/workflows/deploy-docs.yml`, Hugo build +
`actions/deploy-pages`; Pages source must be "GitHub Actions" in the repo
settings):

```bash
hugo -s docs --cleanDestinationDir   # local build
```

Content types: `docs/content/reference/` (one page per command, categorized
sidebar), `docs/content/examples/` (GIF grid + per-example pages with live
code from the `.rs` files via a module mount). Fonts: Suisse Int'l /
Suisse Int'l Mono from `docs/static/fonts/`. GIFs in `docs/static/gifs/` are
committed (rendered locally with `cargo run --example <name>`).
