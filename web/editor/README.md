# Hipparchia Web Editor

Single-page browser editor that joins the in-browser Rust compiler worker (`web/rustc-in-browser`) with the browser WebAssembly runtime (`web/pkg`) in the same monochrome permacomputing terminal UI as `crates/hipparchia-editor`.

## Hosted Web Editor

Open the hosted editor directly at **https://timrodenbroeker.github.io/hipparchia/web-editor/**. It can be installed as an app (PWA) from your browser and works offline after the first load once the compiler toolchain is cached.

## Run Locally (Contributors)

One command builds any missing artifacts (reusing `web/build.sh` and `web/rustc-in-browser/scripts/build-artifacts.sh`; large toolchain binaries stay gitignored under `web/rustc-in-browser/dist/`) and serves the editor, runtime, and compiler assets on one localhost port:

```bash
./web/editor/run.sh
```

Open: **http://127.0.0.1:4174/editor/** (visiting `http://127.0.0.1:4174/` redirects automatically).

Optional environment variables and flags:
- `PORT=4174 HOST=127.0.0.1 ./web/editor/run.sh` — change bind host or port.
- `CARGO_TARGET_DIR=$HOME/Library/Caches/hipparchia-shared-target ./web/editor/run.sh` — share Cargo build artifacts across checkouts when rebuilding `riwl_wasm.wasm` or `hipparchia-wasm`.
- `./web/editor/run.sh --rebuild` — force rebuilding all runtime, TypeScript, and toolchain outputs.

## Features

- **In-browser Rust compilation + live reload:** Reuses `web/rustc-in-browser/public/worker.js` (`rustc.wasm` + `riwl_wasm.wasm` + `sysroot.bundle`) and `web/pkg` (`loadSketch` / `WebSketchRunner`, WebGPU with CPU fallback).
- **Desktop-aligned layout & syntax highlighting:** Monochrome chrome (dark & light via `[THEME:DARK]`/`[THEME:LIGHT]` or `Ctrl/Cmd+I`), nine-color Rust syntax palette toggleable to greyscale styling (`Ctrl/Cmd+Shift+H`), resizable panes, and the desktop status bar.
- **Files, sharing, templates & explorer:** `[OPEN]` local `.rs` files, `[NEW]` starter sketch, `[SAVE]` to persist locally and download `.rs`, `[SHARE]` to copy a self-contained `#sketch=` URL link, `[AUTO:ON]` compile on pause, and a filterable `[EXPLORER]` sidebar (`Ctrl/Cmd+B`, hidden by default) with `MY SKETCHES` (persisted in `localStorage`), `TEMPLATES (5)`, and `EXAMPLES`.
- **Playback & GIF export:** `[PAUSE]`/`[PLAY]`, `[RESTART]`, `[STEP]`, `[LOOP:ON]`, and `[EXPORT GIF]` (`Ctrl/Cmd+E` / `Alt+E`) recording raw frames into the 128 KB budget preview overlay with an **Optimize** tab (speed/delay, frame skipping, 2–128 grey levels preserving highlight spot colour, Floyd/Bayer/BlueNoise dithering, 1x–4x integer scaling, lossy compression, lossless transparency frame differencing, loop count, and target-size KB auto-fit running in a Web Worker) and a `[DOWNLOAD .GIF]` button.
- **Output pane:** `[PROBLEMS (n)]` and `[RAW]` tabs (including `[SKETCH LOG]` output) with clickable diagnostic jumps (`F8` / `Shift+F8`), one-click `[ADD sketch!(...);]` quick fix for missing `main` (`E0601`), and fault-tolerant live reload.
- **Help overlay:** Press `F1` or `Ctrl/Cmd+/` (or click `[HELP:F1]`) to view all keyboard shortcuts, including browser-safe alternatives where browsers reserve keys (`Alt+N`, `Alt+O`, `Alt+R`, `Alt+1..4`).
- **Self-hosted AI Coach models:** See [WEBLLM_MODELS.md](WEBLLM_MODELS.md) for the pinned toolchain, rebuild commands, hosting layout, and localhost testing override for the 8K Gemma 4 E4B and E2B WebLLM builds.
