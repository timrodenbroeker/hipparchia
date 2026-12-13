---
title: "Editor"
description: "Desktop editor for Hipparchia sketches with a bundled Rust toolchain, compile-on-save WebAssembly preview, output pane, and GIF export."
---

The Hipparchia Editor is a standalone desktop editor for Hipparchia sketches. It puts a terminal-style code editor next to a live preview canvas, compiles your `.rs` sketch to WebAssembly (`wasm32-unknown-unknown`) against `hipparchia-sketch` whenever you save, and exports animated GIFs with a 128 KB budget check.

You can also run the [Hipparchia Web Editor](../web-editor/) directly in your browser with no installation required (see [Web editor](#web-editor) below for details).

## Install

Prebuilt installers are published on [GitHub releases](https://github.com/timrodenbroeker/hipparchia/releases/latest). Every platform archive bundles a self-contained minimal Rust 1.100.1 toolchain (`rustc`, `cargo`, and `rust-std` for `wasm32-unknown-unknown`) plus `hipparchia-sketch`, so no separate Rust, Xcode, Visual Studio, or system linker setup is needed.

### macOS

Download `Hipparchia-Editor-<version>-macos-arm64.dmg` (Apple Silicon) or `Hipparchia-Editor-<version>-macos-x86_64.dmg` (Intel), open the disk image, and drag `Hipparchia Editor.app` into `Applications`.

The macOS builds are ad-hoc signed (not notarized with an Apple Developer ID). On first launch, if macOS blocks the app, open System Settings → Privacy & Security and click Open Anyway, or clear the quarantine attribute in Terminal:

```bash
xattr -cr "/Applications/Hipparchia Editor.app"
```

### Windows

Download and run the per-user installer `Hipparchia-Editor-<version>-windows-x86_64-setup.exe`. It installs into `%LOCALAPPDATA%\Programs\Hipparchia Editor` with no administrator prompt, creates a Start Menu shortcut (and an optional Desktop shortcut), registers an uninstaller in Windows Apps & Features, and keeps your settings and downloaded AI models on uninstall unless you opt in to remove them.

The Windows installer is not yet Authenticode-signed, so Windows SmartScreen may show a warning on first run (click **More info → Run anyway**).

A self-contained portable archive (`Hipparchia-Editor-<version>-windows-x86_64-portable.zip`) is also published on each release if you prefer to extract and run `hipparchia-editor.exe` directly — keep the `toolchain`, `crates`, and `llama` directories alongside `hipparchia-editor.exe`.

### Linux

Download `Hipparchia-Editor-<version>-linux-x86_64.tar.xz` (x86_64, glibc 2.31+) and extract it. Run `./hipparchia-editor` directly from the extracted directory, or run `./install.sh` to install user-locally into `~/.local/opt/hipparchia-editor` with a `~/.local/bin/hipparchia-editor` symlink and desktop launcher.

**Linux requirements:**

- **Editor and bundled Rust toolchain:** x86_64 Linux with `glibc 2.31+`.
- **Built-in AI Coach engine (`llama-server`):** x86_64 Linux with `glibc 2.34+` and `libstdc++` (`GLIBCXX_3.4.30`, i.e. Debian 12+ or Ubuntu 22.04+). Its OpenMP (`libgomp.so.1`) and OpenSSL 3 (`libssl.so.3`, `libcrypto.so.3`) runtime libraries are bundled inside `llama/`. Vulkan (`libvulkan1` + GPU Vulkan drivers) is optional; without it, the built-in engine falls back to CPU automatically. On older distributions, you can still use the editor and connect the AI Coach to **My own server**.

### From source

If you already have a Rust toolchain installed locally, add the WebAssembly target and run the editor from the repository root:

```bash
rustup target add wasm32-unknown-unknown
cargo run -p hipparchia-editor
```

You can also pass a sketch path directly: `cargo run -p hipparchia-editor -- examples/dither.rs`.

## Opening and creating sketches

Launching the editor without a file argument reopens your last sketch, or opens the default starter sketch (`untitled.rs` in the `hipparchia-editor/sketches` folder inside your app local data directory). The status bar and window title show the active file's path (hover for the full path, or click `[SHOW]` to reveal it in Finder / File Explorer / your file manager).

- Click `[OPEN]` or press `Ctrl/Cmd+O` to open any `.rs` sketch file.
- Click `[NEW]` or press `Ctrl/Cmd+N` to create a new sketch (from the Minimal template in your My Sketches folder once one is configured, or via a save dialog).
- Click `[SAVE AS]` or press `Ctrl/Cmd+Shift+S` to save a copy under a new `.rs` name and switch to it. The first `[SAVE]` (`Ctrl/Cmd+S`) on the default `untitled.rs` also prompts for a name so the starter file is not silently overwritten.
- Press `Ctrl/Cmd+B` to show or hide the Explorer sidebar (hidden by default; `Ctrl/Cmd+1` opens and focuses it).

The Explorer sidebar has three sections:

- `My Sketches` — pick a folder of your own `.rs` files (remembered across sessions in plain-text `settings.txt`).
- `Templates` — create a new editable sketch from any of the five [Boilerplates](/boilerplates/).
- `Examples` — browse and run the bundled read-only framework examples (including their image assets). Click `[DUP]` or press `Ctrl/Cmd+D` to copy the active example and its assets into My Sketches so you can edit it.

## Compile on save and live preview

Press `Ctrl/Cmd+S` (or click `[SAVE]`) to save the file and recompile it to `wasm32-unknown-unknown` using `hipparchia-sketch` — the WebAssembly guest crate that exposes the same Hipparchia API as `hipparchia`. When the build finishes, the updated sketch loads in the preview pane on the right.

- External edits saved to the open file by another editor are detected automatically and trigger a rebuild. If the editor buffer has unsaved edits, a banner lets you choose `[RELOAD]` or `[KEEP]`.
- If compilation fails, the last working sketch keeps running uninterrupted in the preview pane. Compiler errors and warnings appear as `[E]` / `[W]` markers in the line-number gutter (hover for the full message) with underlines on the affected spans.
- Moving and clicking the pointer over the preview canvas updates `mouse_x()`, `mouse_y()`, and `mouse_pressed()` in the sketch.

## Output pane

The bottom Output pane is open by default. Toggle it with `Ctrl/Cmd+J` or `[OUTPUT]`, and focus it with `Ctrl/Cmd+4`. Click the tab labels or press `Tab` while the Output pane is focused to switch between its two tabs:

- `Problems` (`[PROBLEMS]`) — structured list of compiler errors and warnings with `line:col`, plus runtime and GIF export errors. Click any row, press `Enter`, or press `F8` / `Shift+F8` from anywhere to jump straight to that line in the code pane. When a sketch is missing `sketch!(Name);` or `sketch!(fn draw);` (`E0601`), Problems offers a one-click `[ADD sketch!(...);]` button that appends it to your file.
- `Raw` (`[RAW]`) — full raw compiler output, runtime and GIF export errors, and `log(...)` output from your sketch under `[SKETCH LOG]` (keeping up to the 200 most recent lines, cleared when the sketch restarts).

## Playback, loop, and restart

The preview toolbar provides transport controls for the running sketch:

- `[PLAY]` / `[PAUSE]` (`Ctrl/Cmd+P` or `F5`) — pause or resume playback.
- `[RESTART]` (`Ctrl/Cmd+R`) — reset the sketch and run again from `setup()` and frame 1.
- `[STEP]` (`F6`) — advance a single frame while paused.
- `[LOOP:ON]` / `[LOOP:OFF]` (`Ctrl/Cmd+L`) — looping is on by default. When a sketch reaches `dur(...)` or calls `exit()`, looping restarts it from `setup()` and frame 1. With looping off, playback pauses on the final frame.

Playback ticks at the sketch's target FPS and pauses automatically whenever the window is unfocused or minimized.

## GIF export

Click `[EXPORT GIF]` or press `Ctrl/Cmd+E` to encode the GIF and open the preview overlay. Export runs a fresh instance of the sketch from frame 1 once, unaffected by preview looping.

- If the sketch calls `save_gif(...)` or `save_gif_to(...)`, the editor uses that FPS and frame count (capped by `dur(...)` if shorter).
- Otherwise, set the `fps:` and `f:` fields in the preview toolbar (defaulting to 15 fps and 60 frames, or `dur` when set).

When export finishes, the preview overlay plays back the encoded `.gif`, reports its file size against Hipparchia's 128 KB budget (green at or under 128 KB, red over), and lets you save it via `[SAVE .GIF]` (desktop) or `[DOWNLOAD .GIF]` (web). A `[GIF .../128KB]` button stays in the toolbar so you can reopen the preview.

Switch to the **Optimize** tab inside the preview overlay to adjust the recorded GIF without re-running the sketch. Re-encoding runs in the background (worker on web, background thread on desktop) and updates the live preview and file size automatically. Defaults reproduce the standard export byte-for-byte; saving from the modal writes the current optimised result. Available controls:

- **Speed / Delay** — speed multiplier presets (`0.5x`, `1x`, `1.5x`, `2x`) and per-frame delay in milliseconds (`10–1000 ms`, in 10 ms GIF steps).
- **Keep frames** — frame skipping to keep every Nth frame (`All`, `1/2`, `1/3`, `1/4`), scaling frame delay proportionally to preserve playback pace.
- **Colours** — number of grey levels (`2–128`) while keeping any spot `highlight(...)` colour intact.
- **Dither** — `Off`, `Floyd` (Floyd-Steinberg), `Bayer` (4x4 ordered), or `BlueNoise` (128x128 tileable blue-noise ordered) dithering.
- **Scale** — whole-number nearest-neighbor multipliers (`1x`, `2x`, `3x`, `4x`) so pixels stay sharp.
- **Lossy** — LZW-aware lossy compression slider (`0` = off, up to `200`) that scales its substitution tolerance to the actual spacing between used grey levels while keeping spot `highlight(...)` pixels untouched and never increasing file size above `0`. On 2–4 level dithered sketches where adjacent greys are far apart, higher settings apply bounded LZW-guided despeckling to isolated 1-pixel speckles; solid high-contrast 2-tone geometric shapes with no close grey levels or dither noise are left mostly untouched (use **Keep frames** or **Frame diff** for those).
- **Frame diff** — lossless inter-frame bounding-box and transparency differencing (stores only changed pixels between frames).
- **Loop** — loop `Forever` or play `N times` (`1–999`).
- **Target KB** — prefilled to `128` KB (Hipparchia's 128 KB budget) with a live indicator showing whether the current file fits; click `[FIT TO TARGET]` to automatically try lossless frame differencing, fewer colours, lossy compression, and frame skipping in order, reporting the chosen settings and whether the result fits. Click `[RESET]` to return to the default export.

## Autocomplete, docs, and live shader checking

Both the desktop and web editors include built-in Rust and WGSL autocomplete backed by Hipparchia's prelude API, reference docs, and `PixelShader` helper library (with zero external language servers):

- **Autocomplete** opens automatically while typing an identifier (2+ characters), after `.`, `::`, and `u.` inside `PixelShader::new(r#"..."#)` strings, or on demand with `Ctrl+Space`. Use `Up`/`Down` to choose, `Tab` or `Enter` to insert, and `Esc` to close. Inside a sketch, `self.` suggests your struct's fields, `List`/`PixelShader` values suggest their methods, and `u.` lists built-in uniforms plus any custom `.uniform("...", ...)` names declared on that shader.
- **Quick docs** appear when hovering over a Hipparchia symbol or by pressing `F2` at the cursor, showing the signature, description, and arguments.
- **Live WGSL shader checking** validates `PixelShader::new(r#"..."#)` strings as you type using `naga` (matching runtime validation). Shader errors map directly to the offending line in your Rust file and appear in the `[PROBLEMS]` tab and line-number gutter alongside compiler diagnostics without blocking compilation.

## Local AI Coach (opt-in)

Both the desktop and web editors include an optional **Coach** panel grounded in Hipparchia's prelude API card and reference docs. It is **off by default**, runs **locally by default** (with optional opt-in support for your own remote OpenAI-compatible model server), and stays completely hidden and inert until you opt in via `[AI:OFF]` in the top bar (or `Ctrl/Cmd+K`).

- **Modes**:
  - `[HINT]` *(default)* — gives a short nudge and a link to the relevant Hipparchia reference page without writing out the full answer.
  - `[EXPLAIN]` — explains what a compiler or shader error means and why it happens. While Coach is open, every row in `[PROBLEMS]` also offers an `[EXPLAIN]` button.
  - `[CODE]` — suggests a minimal fix and compiles it through the editor's own Rust compiler before `[APPLY]` appears. If the suggestion does not build, `[APPLY]` is not shown.
- **Desktop setup (built-in engine by default)**: Prebuilt desktop releases bundle `llama-server` (from [llama.cpp](https://github.com/ggml-org/llama.cpp), MIT license) right inside the app — nothing extra to install or start. On first opt-in, choose a curated Q4_K_M GGUF model (`Qwen2.5-Coder 1.5B` default, `Qwen2.5-Coder 0.5B`, `Qwen3.5 2B`, `Ministral 3 3B`, `SmolLM2 1.7B`, or `Llama 3.2 1B`; an optional **Experimental models** toggle also reveals `Codestral 22B` under the Mistral AI Non-Production License with an explicit download confirmation), review its download size, license, and free disk space, and download it with SHA-256 verification into your local app data directory. The editor starts `llama-server` silently in the background on `127.0.0.1` (using Metal on Apple Silicon or Vulkan on Windows/Linux with automatic CPU fallback) only while Coach is open, and stops it when Coach is turned off, models are switched, or the editor exits. Delete downloaded weights anytime with `[REMOVE]`.
- **Using your own local server (optional)**: In the opt-in dialog or the Coach `[CFG]` drawer (and automatically in source/dev builds without a bundled `llama-server`), you can switch the engine to **My own server** to connect to a local OpenAI-compatible endpoint (`http://localhost:11434/v1` by default, listing available models via `GET /v1/models`). For example, with [Ollama](https://ollama.com):

```bash
ollama serve
ollama pull qwen2.5-coder:1.5b
```

  You can also point `[CFG]` (or `ai_engine=external`, `ai_endpoint=`, `ai_model=` in `settings.txt`) at LM Studio (`http://localhost:1234/v1`), your own `llama-server` (`http://localhost:8080/v1`), or a remote server on your network or domain (see [Coach: using a remote server](#coach-using-a-remote-server) below).
- **Using an installed CLI agent (desktop only, optional)**: Switch the engine to **CLI Agent** (`ai_engine=cli` in `settings.txt`) to run Claude Code (`claude`), OpenCode (`opencode`), or Mistral Vibe (`vibe`) already installed on your machine behind a one-time cloud/external opt-in notice (see [CLI Agent (cloud)](#cli-agent-cloud) below). Not available in the web editor.
- **Web editor setup (in-browser WebGPU or remote server)**: Enabling `[AI:OFF]` opens an opt-in dialog where you can choose either **In-browser (WebGPU)** or **Remote server (OpenAI-compatible)**:
  - **In-browser (WebGPU)** lists local models (including `Qwen2.5-Coder 1.5B` default, `Qwen2.5-Coder 0.5B`, `Qwen3.5 2B`, `SmolLM2 1.7B`, and `Llama 3.2 1B`), their download sizes, and a browser storage check. WebLLM is loaded lazily only after opt-in, weights are cached by the browser (never precached by the PWA), and `[REMOVE]` deletes the downloaded model.
  - **Remote server (OpenAI-compatible)** connects directly to your own server without loading WebLLM at all, and works even in browsers without WebGPU.
- **Teacher / workshop switch**: Pass `--no-ai` to the desktop editor, add `?ai=off` to the web editor URL, or add `ai=off` to `settings.txt` to hide the Coach completely while keeping static API/WGSL autocomplete and live shader checking active.

### Coach: using a remote server

Both the desktop editor (**My own server**) and the web editor (**Remote server (OpenAI-compatible)**) can connect to a model server running on another machine on your LAN or behind an `https://` domain (such as an Ollama, LM Studio, vLLM, or `llama-server` instance).

- **One-time trust confirmation**: Loopback URLs (`localhost`, `127.0.0.1`, `[::1]`) on desktop connect directly with no notice. Any non-loopback server on desktop — and any remote server configured in the web editor — shows a one-time notice (*"Your sketch code and questions will be sent to `<host>`. Only use servers you trust."*) before sending any request. Confirmed hosts are remembered per host in `settings.txt` (`ai_trusted_hosts=`) on desktop and in browser `localStorage` on web.
- **Models and context window**: Available models are fetched from `GET /v1/models` and chat requests use the standard OpenAI-compatible `POST /v1/chat/completions` streaming path (with the same prompts, rendering, history, no-thinking hints, and CODE compile gate as local engines). If the server reports a model's context length in `/v1/models`, Coach uses it for the prompt budget; otherwise it uses the default budget.
- **HTTPS rule in the web editor**: When the web editor is served over `https://` (such as GitHub Pages), browsers block plain `http://` requests as **mixed content**, so only `https://` server URLs are allowed. Plain `http://` server URLs are permitted only when running the web editor locally from `http://localhost` / `http://127.0.0.1` during development.

#### Configuring Ollama for LAN or web editor access

By default Ollama binds only to `127.0.0.1` and rejects cross-origin browser requests. To reach Ollama from another machine or from the web editor, set `OLLAMA_HOST` and `OLLAMA_ORIGINS` before starting Ollama:

```bash
# Listen on all interfaces (needed for LAN access or a reverse proxy on another host)
export OLLAMA_HOST=0.0.0.0:11434

# Allow the hosted web editor (and local dev server if developing locally)
export OLLAMA_ORIGINS="https://timrodenbroeker.github.io,http://127.0.0.1:4174,http://localhost:4174"

ollama serve
```

Then enter your server's URL in Coach (for example `http://192.168.1.50:11434/v1` on desktop/local-dev, or `https://ollama.yourdomain.com/v1` behind an HTTPS reverse proxy). Bare origins like `https://ollama.yourdomain.com` are automatically normalized to `/v1`.

#### Using a server behind Cloudflare Access

If your remote server is protected by **Cloudflare Access**, you can authenticate in either of two ways:

1. **IP allowlist**: Add your IP address to a Bypass policy on the Access application (no credentials needed in the editor).
2. **Service token** *(useful when switching computers or networks)*:
   - In **Cloudflare Zero Trust**, go to **Access → Service Auth → Service Tokens** and create a service token to get a **Client ID** and **Client Secret**.
   - In your Access application's policies, add a **Service Auth** policy matching that service token.
   - In the Hipparchia editor's remote server settings (desktop opt-in / `[CFG]` or web opt-in / `[MODEL]`), expand **Cloudflare Access service token (optional)** and enter the **Client ID** and **Client Secret**. The secret field is masked, stored locally (`settings.txt` on desktop; this browser's `localStorage` on web), and sent as `CF-Access-Client-Id` and `CF-Access-Client-Secret` **only** to that configured server host.
   - **Web editor CORS preflight**: Because Ollama itself does not list `CF-Access-Client-Id` or `CF-Access-Client-Secret` in its CORS response headers, enable **CORS settings** on your Cloudflare Access application so Cloudflare answers browser preflight (`OPTIONS`) requests directly:
     - **Allow origins**: `https://timrodenbroeker.github.io` *(plus your local dev origin if needed)*
     - **Allow headers**: `CF-Access-Client-Id`, `CF-Access-Client-Secret`, `Content-Type`, `Authorization`
     - **Allow methods**: `GET`, `POST`, `OPTIONS`

     Ollama itself only needs `OLLAMA_ORIGINS` to include `https://timrodenbroeker.github.io`.

#### Common remote server errors

- **Blocked by CORS / unreachable in the web editor**: Browsers hide detailed CORS rejection reasons behind a generic network error (`Failed to fetch`). Coach displays *"Cannot reach the remote model server (unreachable host, TLS error, or blocked by CORS)"* — verify that `OLLAMA_ORIGINS` includes the editor's exact origin (and, when using Cloudflare Access service tokens, that the Access app's CORS settings allow `CF-Access-Client-Id` and `CF-Access-Client-Secret`).
- **HTTP 401 / 403 or login redirect**: Coach reports *"The server refused the connection (HTTP 401/403). If it is behind Cloudflare Access, allow your IP or add a service token."*
- **TLS / certificate error**: Desktop reports *"TLS connection to the model server failed"* when the server's HTTPS certificate is expired, untrusted, or does not match the hostname.
- **Mixed content (web editor)**: Entering an `http://` URL while the editor is served over `https://` is rejected before sending a request with a message explaining that browsers block mixed content.

### CLI Agent (cloud)

On desktop, you can set the Coach engine to **CLI Agent** (`ai_engine=cli` in `settings.txt`) to run a CLI coding agent you already have installed on your computer instead of the bundled local model or an OpenAI-compatible HTTP server.

- **Desktop only**: The web editor cannot spawn local processes, so CLI Agent is available only in the desktop editor.
- **Read-only Coach by default**: CLI Agent uses the same `HINT`, `EXPLAIN`, `CODE`, and `ASK` modes, Hipparchia reference links, `rustc` compile gate, unified diff view, and `[APPLY]` button as the other engines. Each tool runs in an empty temporary working directory with its file, web, and terminal tools disabled. The optional [Agent mode](#agent-mode) lets `CODE` requests edit the sketch through Hipparchia's own tools.
- **Explicit one-time opt-in (revocable)**: Before sending the first CLI request, Coach shows a tool-specific notice explaining what is sent and where it goes, and refuses to spawn any CLI until you confirm (`ai_cli_cloud_opted_in=true`). You can revoke this opt-in anytime in `[CFG]` via `[REVOKE CLI OPT-IN]`.
- **Binary discovery and manual override**: Because GUI apps on macOS, Linux, and Windows often start without shell-profile `PATH` entries, Hipparchia searches `PATH`, common user install directories (`~/.local/bin`, `~/.opencode/bin`, `~/.claude/local`, Homebrew, npm/bun/nvm/volta/uv/pipx dirs, and Windows `%LOCALAPPDATA%` / `%APPDATA%\npm` `.exe`/`.cmd` shims), and a cached login-shell `PATH` snapshot on macOS/Linux. You can also click `[BROWSE]` in `[CFG]` to point directly at a binary (`ai_cli_path=`), and optionally set a model (`ai_cli_model=`).
- **Supported tools**:
  - **Claude Code (`claude`)** — runs `claude -p --output-format stream-json --verbose --include-partial-messages` with `--tools ""`, `--safe-mode`, `--strict-mcp-config`, `--disable-slash-commands`, `--permission-prompts none`, `--no-session-persistence`, and Hipparchia's Coach `--system-prompt`, passing the prompt over `stdin`. Preflight checks login status with `claude auth status` (sign in with `claude auth login` or set `ANTHROPIC_API_KEY`).
  - **OpenCode (`opencode`)** — runs `opencode acp` (Agent Client Protocol over `stdio`, one session per Coach conversation) with `OPENCODE_DISABLE_PROJECT_CONFIG=true`, `permission: {"*": "deny"}`, and ACP permission requests denied. Preflight discovers configured models via `opencode models` (sign in with `opencode auth login` or configure providers in `~/.config/opencode`).
  - **Mistral Vibe (`vibe`)** *(untested against the real tool)* — built from Mistral's official CLI documentation; runs `vibe --output streaming --disabled-tools "*" --max-turns 1 -p` (prompt over `stdin`, without `--auto-approve`). Configure credentials with `vibe --setup` or `MISTRAL_API_KEY` (or a local model in `~/.vibe/config.toml`).
- **Privacy and provider terms caveats**:
  - Unlike the built-in local engine, CLI agents pass your current sketch code, compiler/shader errors, questions, and retrieved Hipparchia reference snippets to whichever model provider that CLI is configured to use. Usage counts against your own subscription or API billing under that provider's terms and privacy policy. Hipparchia never reads, extracts, or proxies your login tokens or API keys; it only spawns your unmodified local binary.
  - **Claude Code (Anthropic)**: Anthropic prohibits modifying the Claude Code binary or extracting/proxying OAuth credentials. Running your own unmodified `claude` binary currently works with a personal Claude subscription or `ANTHROPIC_API_KEY`, though third-party GUI invocation of consumer subscriptions is an evolving policy area — use `ANTHROPIC_API_KEY` if you want unambiguous API-billed compliance.
  - **OpenCode**: OpenCode is open source and designed for editor integration via `opencode acp`. Where your data goes depends on the model you select: `ollama/*` models stay on your machine, BYO API providers send data to that provider, paid OpenCode Zen models state no retention, and **free OpenCode Zen models retain data** per `opencode.ai/docs/zen`.
  - **Mistral Vibe (Mistral AI)**: Mistral is EU-hosted by default, but free/consumer tiers may use inputs and outputs for model training unless opted out in your Mistral privacy settings, and standard API requests are retained for 30 days for abuse monitoring. Check `~/.vibe/config.toml` if you also want to review Vibe's local telemetry settings.
- **Classroom / workshop lock (`ai=off`)**: Setting `ai=off` in `settings.txt` or passing `--no-ai` hides and disables CLI Agent completely, identically to the Built-in and My Server engines.

#### Agent mode

Agent mode lets the CLI agent change your sketch, but only through a small set of tools that Hipparchia provides. It is off by default.

- **Turning it on**: With the CLI Agent engine selected, click `[AGENT]` in the Coach status bar (it shows `[AGENT*]` when on). The choice is remembered (`ai_cli_agent_mode=true` in `settings.txt`). With agent mode off, CLI Agent behaves exactly as the read-only Coach described above.
- **Which requests use it**: Only `CODE` requests, including a question typed while `[CODE]` is selected. `HINT`, `EXPLAIN`, and `ASK` stay chat-only.
- **What the agent can do**: For each request, Hipparchia starts a private tool server on `127.0.0.1` (random port, random access token, stopped when the request ends or is cancelled). The agent has exactly five tools:
  - `read_sketch`: the code open in the editor, with line numbers, including unsaved changes and read-only examples.
  - `list_diagnostics`: the current `rustc` and WGSL shader errors.
  - `lookup_hipparchia_docs`: the Coach's API card and reference pages.
  - `compile_sketch`: compiles a candidate with Hipparchia's own bundled toolchain and shader validator, without touching your file or editor.
  - `propose_sketch_edit`: stages a complete new version of the sketch for you to review. It is compiled first, and the agent sees any errors so it can fix them and try again.
- **What the agent cannot do**: It has no shell, cannot read or write files, and has no web or network tools of its own. Each request is limited to 40 tool calls.
- **Live activity**: While the agent works, the Coach lists each step (read the sketch, checked docs, compiled, proposed edit).
- **Review, apply, and undo**: When the agent finishes with an edit that builds, the Coach shows it in the usual diff view with `[APPLY]` and `[REJECT]`. Nothing changes until you click `[APPLY]`, and one `Cmd/Ctrl+Z` restores your previous code. An edit that does not build is shown with the compiler messages and cannot be applied. If you edited the sketch while the agent was working, `[APPLY]` is refused so your newer changes are never overwritten; ask again instead. For a read-only example, click `[DUP]` first. `[STOP]` ends the agent and discards anything it staged.
- **Per-tool notes**:
  - **Claude Code**: runs with `--tools ""` (no built-in tools), `--strict-mcp-config` with a temporary config that lists only Hipparchia's tool server (deleted after the request), `--setting-sources ""`, `--allowedTools` limited to the five Hipparchia tools, `--permission-prompts none`, and `--no-session-persistence`. `--safe-mode` is not used in agent mode because it also turns off the Hipparchia tool server.
  - **OpenCode**: runs a fresh `opencode acp` session for each request with every permission denied except Hipparchia's tools (`permission: {"*": "deny", "hipparchia_*": "allow"}`), Hipparchia's tool server passed in the session's `mcpServers`, and any other permission request refused.
  - **Mistral Vibe**: stays chat-only, and `[AGENT]` is not available for it. Vibe can only add a tool server through your own Vibe configuration, which Hipparchia does not change.
- **Privacy**: Agent mode sends the same things as chat (your sketch source, errors, questions, and reference snippets) to the provider your CLI uses, plus the results of the tools the agent calls, which are also your sketch, its errors, and Hipparchia docs.
- **Classroom lock**: `ai=off` and `--no-ai` hide `[AGENT]` along with the rest of the Coach.

## Updates

The desktop editor checks GitHub Releases (`timrodenbroeker/hipparchia`) in the background on launch, whenever the window regains focus or visibility (at most once every 10 minutes), and once every 24 hours while left open for newer stable releases (drafts and prereleases are ignored, and offline or API errors fail silently). You can also check manually at any time from the Help overlay (`F1` → `[CHECK FOR UPDATES]`).

When a signed update is available, an `[UPDATE vX.Y.Z]` chip appears in the top bar. Clicking it opens the release notes with three choices:

- **`[INSTALL & RESTART]`** — downloads the release package for your platform, verifies both its SHA-256 checksum and its minisign signature against the editor's embedded public key (there is no unsigned fallback), replaces the editor together with its bundled Rust toolchain and `llama-server`, and restarts automatically. Your settings (`settings.txt`), sketches, and downloaded AI Coach models stay untouched.
  - **macOS**: downloads the `.dmg`, preserves the bundle signature, clears `com.apple.quarantine`, atomically swaps `Hipparchia Editor.app` (keeping a temporary backup until the updated app launches), and relaunches.
  - **Windows**: runs the signed per-user installer silently for your account and relaunches (portable `.zip` installs perform a staged folder swap after exit).
  - **Linux**: swaps the installation directory in place when writable (such as `~/.local/opt/hipparchia-editor`), or offers `[OPEN RELEASE PAGE]` if installed in a read-only system directory.
- **`[LATER]`** — closes the dialog and hides the chip for the current session.
- **`[SKIP THIS VERSION]`** — remembers the skipped version in `settings.txt` so you will not be prompted again until a newer release is published.

To turn off automatic update checks completely (for classrooms or offline machines), launch with `--no-update-check` or add `update_check=off` to `settings.txt`.

## Themes and syntax colors

The editor uses a monochrome terminal interface with Dark and Light themes (inverted black, white, and grays) that initially follows your system preference. Click `[THEME:DARK]` / `[THEME:LIGHT]` or press `Ctrl/Cmd+I` to switch; the choice is saved in `settings.txt`.

Press `Ctrl/Cmd+Shift+H` to toggle syntax colors on or off.

## Keyboard shortcuts

Press `F1` or `Ctrl/Cmd+/` at any time to open the built-in Help overlay.

| Shortcut | Context | Action |
|---|---|---|
| `Ctrl/Cmd+S` | Global | Save & compile / live-reload sketch |
| `Ctrl/Cmd+Shift+S` | Global | Save sketch as... |
| `Ctrl/Cmd+O` | Global | Open sketch file (`.rs`) |
| `Ctrl/Cmd+N` | Global | New sketch |
| `Ctrl/Cmd+D` | Global | Duplicate active read-only example into My Sketches |
| `Ctrl/Cmd+B` | Global | Toggle Explorer sidebar |
| `Ctrl/Cmd+J` | Global | Toggle Output pane |
| `Ctrl/Cmd+K` | Global | Toggle opt-in local AI Coach panel (when not disabled) |
| `Ctrl/Cmd+1` | Global | Focus Explorer pane |
| `Ctrl/Cmd+2` | Global | Focus Code editor pane |
| `Ctrl/Cmd+3` | Global | Focus Render preview pane |
| `Ctrl/Cmd+4` | Global | Focus Output pane |
| `Ctrl/Cmd+P` or `F5` | Global | Play / Pause preview |
| `Ctrl/Cmd+R` | Global | Restart preview from frame 1 |
| `F6` | Global | Step one frame (when paused) |
| `Ctrl/Cmd+L` | Global | Toggle Loop playback |
| `Ctrl/Cmd+E` | Global | Export GIF (128 KB preview, Optimize tab & save) |
| `Ctrl/Cmd+I` | Global | Invert theme (Dark / Light) |
| `Ctrl/Cmd+Shift+H` | Global | Toggle syntax colors |
| `Ctrl+Space` | Code | Trigger autocomplete popup (`Up`/`Down`, `Tab`/`Enter`, `Esc`) |
| `F2` | Code | Show documentation for symbol at cursor |
| `F8` / `Shift+F8` | Global | Jump to next / previous error or warning |
| `F1` or `Ctrl/Cmd+/` | Global | Toggle Help overlay |
| `Esc` | Global | Close active overlay |
| `j` / `k` or `Up` / `Down`, `Enter` | Explorer | Navigate tree & open sketch / create from template |
| `d` / `f` / `r` | Explorer | Duplicate example / Pick folder / Refresh sketches |
| `j` / `k` or `Up` / `Down`, `Enter`, `Tab` | Output | Select diagnostic, jump to line, switch Problems / Raw |

## Web editor

The hosted [Hipparchia Web Editor](../web-editor/) pairs an in-browser Rust compiler Web Worker (`web/rustc-in-browser/`, using `rustc.wasm` and the `riwl_wasm.wasm` static linker) with the browser WebAssembly sketch runtime (`web/pkg/`, WebGPU with a CPU fallback) in the same monochrome terminal UI as the desktop editor.

The hosted web editor is installable as an app (PWA) from your browser's address bar or menu and works offline after the first load once the compiler toolchain has been cached.

Because compilation runs entirely inside the browser against a prepacked sysroot (`std` plus `hipparchia-sketch`) with no Cargo resolver, sketches in the web editor are limited to `std` and Hipparchia — no external crates.

To share a sketch without uploading it anywhere, click `[SHARE]` in the top bar. The editor compresses your code in the browser into the URL fragment (`#sketch=<v>.<payload>`, which is never sent to a server), copies the link to the clipboard, and updates the address bar. Opening a shared link loads the code for review without running it automatically until you press `[RUN]` (preserving any unsaved work in `My Sketches`), while built-in example links (`?example=<id>`) continue to open and run directly.

### Running locally (for contributors)

To develop or test changes to the web editor from a repository checkout, you need `cargo` with the `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`), `node` (>= 20), `curl`, `tar`, `zstd`, `xz`, and `python3` (plus `wasm-pack` if passing `--rebuild`):

```bash
./web/editor/run.sh
```

On the first run, the script downloads and builds the compiler and runtime artifacts (stored gitignored under `web/rustc-in-browser/dist/`) and starts a local server. Open `http://127.0.0.1:4174/editor/` in your browser. Pass `HOST` / `PORT` environment variables to change the address, or `--rebuild` to rebuild all artifacts.
