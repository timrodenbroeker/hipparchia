# hipparchia-editor

Desktop editor for [Hipparchia](https://github.com/timrodenbroeker/hipparchia) sketches: side-by-side code editor and live WebAssembly preview built in Rust with `eframe`/`egui`.

## Prerequisites

- Rust toolchain (`cargo` and `rustc`) with the `wasm32-unknown-unknown` target installed:
  ```bash
  rustup target add wasm32-unknown-unknown
  ```

## Running

From the workspace root:

```bash
# Open the default starter sketch
cargo run -p hipparchia-editor

# Open an existing sketch file
cargo run -p hipparchia-editor -- examples/dither.rs
```

## Features

- **Permacomputing monochrome terminal UI**: single embedded MIT-licensed monospace font (`assets/fonts/Hack-Regular.ttf`), strictly monochrome chrome (black, white, two grays; light/dark by exact inversion), zero rounded corners/shadows/gradients/icons/animations, crisp 1px rules, vim-style `~` empty-line tildes, and an inverted bottom status line. The live sketch canvas renders real pixels.
- **Built-in plugin architecture** (`src/plugin.rs`): syntax highlighting (`SyntaxPlugin`), text-tree file explorer (`ExplorerPlugin`), compiler diagnostics & logs (`OutputPlugin`), and GIF export (`GifExportPlugin`) are separate built-in modules behind the `EditorPlugin` trait, registering their panes, commands, and shortcuts. UI modules avoid desktop-only APIs so the same UI layer remains web-buildable.
- **Text-tree explorer**: browse all bundled read-only framework **Examples** (with image assets resolved and one-click/shortcut Duplicate into My Sketches), create sketches from the 5 starter **Templates** (`docs/content/boilerplates.md`), and manage your remembered **My Sketches** folder (stored in plain-text `settings.txt`).
- **Rust syntax highlighting (nine colors or grayscale in dark & light themes) & inline diagnostics**: zero-dependency Rust tokenizer (toggle color / grayscale with `Ctrl/Cmd+Shift+H`) with a line-number gutter, `[E]`/`[W]` markers with hover tooltips, span underlines, and a clickable/keyboard-navigable **Problems** list (`F8`/`Shift+F8`) while keeping the last working sketch running on failed builds.
- **Reactive low-power playback & loop toggle**: repaints only on state change (zero continuous repaint when paused, unfocused, or idle), ticks strictly at the sketch's own FPS, and loops seamlessly from `setup()` and frame 1 when `dur()` or `exit()` is reached (`Ctrl/Cmd+L`).
- **GIF export with 128 KB budget preview & Optimize tab**: uses the sketch's `save_gif` settings (or FPS/Frames inputs when none are set) via `SketchRunner::record_gif_frames`, records exact frames once (unaffected by preview looping), previews the GIF against Hipparchia's 128 KB budget (green under, red over), and includes an **Optimize** tab (speed/delay, frame skipping, 2–128 grey levels preserving highlight spot colour, Floyd/Bayer/BlueNoise dithering, 1x–4x integer scaling, lossy compression, lossless transparency frame differencing, loop count, and target-size KB auto-fit on a background thread) before saving via `[SAVE .GIF]`.
- **Keyboard-first with plain Help overlay**: press `F1` or `Ctrl/Cmd+/` for all core and plugin shortcuts.
- **Centralized toolchain resolver**: `src/toolchain.rs` (with `HIPPARCHIA_TOOLCHAIN_DIR` and `<exe_dir>/toolchain` overrides) ready for Phase 3 bundled toolchains.
