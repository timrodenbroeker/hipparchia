use crate::autocomplete::{
    merge_diagnostics, AutocompletePlugin, AutocompleteState, LiveWgslChecker,
};
use crate::coach::{
    assemble_agent_prompt, assemble_prompt_with_budget, check_candidate_sketch,
    check_server_endpoint_access, format_builtin_sidecar_exit_error, format_code_diff_summary,
    resolve_coach_engine, spawn_cli_agent_edit_request, spawn_cli_coach_request,
    spawn_coach_request, spawn_fetch_models, spawn_model_download, spawn_probe_cli_tool,
    spawn_start_sidecar, validate_server_endpoint, CandidateCheck, CoachEvent, CoachMode,
    CoachPromptContext, CodeVerifyResult, EndpointAccessCheck, DEFAULT_COACH_ENDPOINT,
    DEFAULT_COACH_MODEL,
};
use crate::coach_agent::{AgentToolbox, CandidateCompiler};
use crate::coach_cli::{
    new_shared_opencode_session, reset_opencode_session, CliAgentError, SharedOpenCodeSession,
};
use crate::coach_format::{format_history_user_text, format_user_turn_label};
use crate::coach_models::{
    default_builtin_model_for_ram, default_models_dir, detect_system_ram_gb, is_model_downloaded,
    model_file_path, remove_downloaded_model, resolve_builtin_model,
    resolve_initial_builtin_model_for_ram, ModelDownloadError,
};
use crate::coach_sidecar::{
    detect_llama_max_gpu_vram_mib, discover_llama_server, probe_llama_server_cached, LlamaSidecar,
    SidecarStartConfig,
};
use crate::coach_ui::{
    agent_edit_applicable_code, apply_agent_outcome, mark_agent_turn_cancelled,
    show_coach_opt_in_dialog, show_coach_panel, AgentEditResolution, AgentTurnState, CoachAction,
    CoachPaneState, CoachPlugin, PendingRemoteConfirm,
};
use crate::code_editor::{replace_code_with_undo, show_code_editor};
use crate::compiler::{BuildEvent, BuildWorker, CompilerConfig};
use crate::diagnostics::{
    append_sketch_macro, detect_missing_sketch_macro, has_missing_main_error, CompilerDiagnostic,
};
use crate::gif_export::{
    export_gif_to_file, export_gif_to_preview, fit_gif_preview_to_target, format_kb,
    is_within_budget, reencode_gif_preview, save_gif_preview_to_file, show_gif_preview_window,
    ExportedGifPreview, GifExportEvent, GifExportPlugin, GifOptimizeEvent, GifPreviewAction,
    DEFAULT_EXPORT_FPS, DEFAULT_EXPORT_FRAMES,
};
use crate::help::show_help_overlay;
use crate::library::{
    create_sketch_from_template, duplicate_example_to_dir, list_user_sketches,
    materialize_bundled_assets, materialize_example_source, BundledExample, BundledTemplate,
    BUNDLED_TEMPLATES,
};
use crate::output_pane::{
    show_output_pane, OutputAction, OutputPaneState, OutputPlugin, OutputTab,
};
use crate::plugin::PluginRegistry;
use crate::runner::{SketchError, SketchRunner};
use crate::settings::{CoachEngine, EditorSettings};
use crate::sidebar::{
    show_explorer, ActiveSidebarItem, ExplorerPlugin, ExplorerState, SidebarAction,
};
use crate::starter::{
    default_sketch_path, default_sketches_dir, ensure_default_sketch_file, DEFAULT_SKETCH_SOURCE,
};
use crate::syntax::{RustSyntaxHighlighter, SyntaxPlugin};
use crate::theme::{apply_theme, install_embedded_font, thin_hrule, MonoPalette};
use crate::toolchain::{ToolchainResolver, ToolchainStatus};
use crate::updater::{
    open_url_in_browser, should_start_update_check, spawn_cleanup_stale_backup_on_launch,
    spawn_install_update, spawn_update_check, unix_now_secs, UpdateCheckTrigger, UpdateConfig,
    UpdateEvent, UPDATE_CHECK_INTERVAL_SECS,
};
use crate::updater_ui::{show_update_dialog, UpdateAction, UpdateUiState};
use crate::watcher::{SketchWatcher, WatchEvent};
use eframe::egui::{
    self, ColorImage, DragValue, Key, KeyboardShortcut, Margin, Modifiers, RichText, Stroke,
    TextureHandle, TextureOptions, Vec2,
};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const SAVE_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::S);
const SAVE_AS_SHORTCUT: KeyboardShortcut =
    KeyboardShortcut::new(Modifiers::COMMAND.plus(Modifiers::SHIFT), Key::S);
const OPEN_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::O);
const NEW_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::N);
const EXPLORER_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::B);
const OUTPUT_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::J);
const COACH_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::K);
const EXPORT_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::E);
const PLAY_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::P);
const RESTART_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::R);
const LOOP_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::L);
const DUP_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::D);
const THEME_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::I);
const HELP_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Slash);
const SYNTAX_SHORTCUT: KeyboardShortcut =
    KeyboardShortcut::new(Modifiers::COMMAND.plus(Modifiers::SHIFT), Key::H);
const FOCUS_1_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Num1);
const FOCUS_2_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Num2);
const FOCUS_3_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Num3);
const FOCUS_4_SHORTCUT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Num4);

const MAX_CONSOLE_LOGS: usize = 200;

/// Optional launch arguments for [`EditorApp`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LaunchOptions {
    /// Initial sketch file to open on startup.
    pub initial_path: Option<PathBuf>,
    /// Optional GIF destination to export automatically once the initial sketch compiles.
    pub auto_export_gif: Option<PathBuf>,
    /// Teacher/instructor switch (`--no-ai`): hides the local AI Coach while keeping autocomplete.
    pub no_ai: bool,
    /// Off switch (`--no-update-check`): skips automatic background GitHub release checks.
    pub no_update_check: bool,
}

impl LaunchOptions {
    /// Parses CLI arguments: `[<sketch.rs>] [--export-gif <out.gif>] [--no-ai] [--no-update-check]`.
    pub fn from_args<I, S>(args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<std::ffi::OsString>,
    {
        let mut opts = Self::default();
        let mut iter = args.into_iter().skip(1);
        while let Some(arg) = iter.next() {
            let os: std::ffi::OsString = arg.into();
            if os == "--export-gif" {
                if let Some(out) = iter.next() {
                    opts.auto_export_gif = Some(PathBuf::from(out.into()));
                }
            } else if os == "--no-ai" {
                opts.no_ai = true;
            } else if os == "--no-update-check" {
                opts.no_update_check = true;
            } else if opts.initial_path.is_none() {
                opts.initial_path = Some(PathBuf::from(os));
            }
        }
        opts
    }

    /// Returns `false` when either `--no-ai` or `ai=off` in `settings.txt` disables the Coach.
    pub fn coach_allowed(&self, settings: &EditorSettings) -> bool {
        !self.no_ai && !settings.ai_disabled
    }

    /// Returns `false` when either `--no-update-check` or `update_check=off` disables update checks.
    pub fn update_check_allowed(&self, settings: &EditorSettings) -> bool {
        !self.no_update_check && !settings.update_check_disabled
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FocusedPane {
    Explorer,
    Code,
    Render,
    Output,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BuildUiState {
    Idle,
    Building,
    Ready { duration: Duration },
    Failed { summary: String, duration: Duration },
}

#[derive(Debug, Clone)]
enum DocumentSource {
    UserFile(PathBuf),
    ReadOnlyExample(&'static BundledExample),
}

const CANVAS_TEXTURE_OPTIONS: TextureOptions = TextureOptions::NEAREST;

/// Compute the screen-space rectangle where the live canvas texture is painted,
/// centered inside `panel_rect` with exact `display_size`.
fn canvas_screen_rect(panel_rect: egui::Rect, display_size: Vec2) -> egui::Rect {
    egui::Rect::from_center_size(panel_rect.center(), display_size)
}

fn map_canvas_mouse(
    pos: egui::Pos2,
    rect: egui::Rect,
    canvas_width: u32,
    canvas_height: u32,
) -> Option<(f32, f32)> {
    if rect.width() <= 0.0 || rect.height() <= 0.0 {
        return None;
    }
    let nx = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0) * canvas_width as f32;
    let ny = ((pos.y - rect.top()) / rect.height()).clamp(0.0, 1.0) * canvas_height as f32;
    Some((nx, ny))
}

struct CanvasPreviewOutput {
    #[cfg(test)]
    canvas_rect: egui::Rect,
    clicked: bool,
    mouse_update: Option<(f32, f32, bool)>,
}

fn show_live_canvas(
    ui: &mut egui::Ui,
    available: Vec2,
    texture_id: egui::TextureId,
    canvas_size: (u32, u32),
    zoom: f32,
    frame_color: egui::Color32,
) -> CanvasPreviewOutput {
    use egui::emath::GuiRounding as _;

    let (canvas_width, canvas_height) = canvas_size;
    let (_, panel_rect) = ui.allocate_space(available);
    let zoom = zoom.max(0.25);
    let desired = Vec2::new(canvas_width as f32 * zoom, canvas_height as f32 * zoom);
    let display_size = fit_preserving_aspect(desired, panel_rect.size() - Vec2::splat(20.0));
    let canvas_rect =
        canvas_screen_rect(panel_rect, display_size).round_to_pixels(ui.pixels_per_point());

    let response = ui.interact(
        canvas_rect,
        ui.scope_id().with("live-canvas"),
        egui::Sense::click_and_drag(),
    );
    response.widget_info(|| egui::WidgetInfo::new(egui::Role::Image));

    let frame_rect = canvas_rect.expand(1.0);
    if ui.is_rect_visible(frame_rect) {
        ui.painter().rect_stroke(
            frame_rect,
            0.0,
            Stroke::new(1.0, frame_color),
            egui::StrokeKind::Inside,
        );
    }
    if ui.is_rect_visible(canvas_rect) {
        egui::Image::new((texture_id, canvas_rect.size())).paint_at(ui, canvas_rect);
    }

    let mouse_update = response
        .hover_pos()
        .filter(|pos| canvas_rect.contains(*pos))
        .and_then(|pos| {
            let (nx, ny) = map_canvas_mouse(pos, canvas_rect, canvas_width, canvas_height)?;
            let pressed = ui.input(|i| i.pointer.primary_down());
            Some((nx, ny, pressed))
        });

    CanvasPreviewOutput {
        #[cfg(test)]
        canvas_rect,
        clicked: response.clicked(),
        mouse_update,
    }
}

fn apply_mouse_to_runner(runner: &mut SketchRunner, mouse: Option<(f32, f32, bool)>) {
    if let Some((mx, my, pressed)) = mouse {
        let frame = runner.frame();
        let cx = mx.clamp(0.0, frame.width as f32);
        let cy = my.clamp(0.0, frame.height as f32);
        runner.set_mouse(cx, cy, pressed);
    }
}

struct ActiveSketch {
    runner: SketchRunner,
    wasm_bytes: Vec<u8>,
    assets_dir: PathBuf,
    texture: Option<TextureHandle>,
    canvas_width: u32,
    canvas_height: u32,
}

impl ActiveSketch {
    fn from_wasm(
        wasm_bytes: Vec<u8>,
        assets_dir: PathBuf,
        initial_mouse: Option<(f32, f32, bool)>,
    ) -> Result<Self, SketchError> {
        let mut runner = SketchRunner::new(&wasm_bytes, &assets_dir)?;
        apply_mouse_to_runner(&mut runner, initial_mouse);
        runner.setup()?;
        apply_mouse_to_runner(&mut runner, initial_mouse);
        runner.step()?;
        let frame = runner.frame();
        let canvas_width = frame.width;
        let canvas_height = frame.height;
        Ok(Self {
            runner,
            wasm_bytes,
            assets_dir,
            texture: None,
            canvas_width,
            canvas_height,
        })
    }

    fn restart(&mut self, initial_mouse: Option<(f32, f32, bool)>) -> Result<(), SketchError> {
        self.runner.reset()?;
        apply_mouse_to_runner(&mut self.runner, initial_mouse);
        self.runner.setup()?;
        apply_mouse_to_runner(&mut self.runner, initial_mouse);
        self.runner.step()?;
        let frame = self.runner.frame();
        self.canvas_width = frame.width;
        self.canvas_height = frame.height;
        Ok(())
    }

    fn sync_texture(&mut self, ctx: &egui::Context) {
        let frame = self.runner.frame();
        self.canvas_width = frame.width;
        self.canvas_height = frame.height;

        let expected_len = (frame.width as usize)
            .saturating_mul(frame.height as usize)
            .saturating_mul(4);
        if frame.width == 0 || frame.height == 0 || frame.rgba.len() != expected_len {
            return;
        }

        let image = ColorImage::from_rgba_unmultiplied(
            [frame.width as usize, frame.height as usize],
            frame.rgba,
        );
        match &mut self.texture {
            Some(tex) => tex.set(image, CANVAS_TEXTURE_OPTIONS),
            None => {
                self.texture =
                    Some(ctx.load_texture("hipparchia-live-canvas", image, CANVAS_TEXTURE_OPTIONS));
            }
        }
    }
}

enum GifOptimizeJob {
    Encode {
        generation: u64,
        options: hipparchia_core::GifOptimizeOptions,
    },
    FitTarget {
        generation: u64,
        base_options: hipparchia_core::GifOptimizeOptions,
        target_bytes: usize,
    },
}

pub struct EditorApp {
    // Theme & plugin registry
    dark_mode: bool,
    palette: MonoPalette,
    plugins: PluginRegistry,
    focused_pane: FocusedPane,
    request_code_focus: bool,
    help_open: bool,

    // Document & library state
    document: Option<DocumentSource>,
    default_untitled_path: PathBuf,
    default_untitled_confirmed: bool,
    last_window_title: String,
    code: String,
    last_disk_contents: String,
    dirty: bool,
    pending_external_contents: Option<String>,
    io_error: Option<String>,
    cursor_line_col: (usize, usize),

    // Explorer & settings
    settings: EditorSettings,
    sidebar_open: bool,
    explorer_state: ExplorerState,
    user_sketches: Vec<PathBuf>,
    bundled_assets_dir: Option<PathBuf>,

    // Code editor syntax, autocomplete, live WGSL check & inline diagnostics
    syntax_enabled: bool,
    highlighter: RustSyntaxHighlighter,
    autocomplete: AutocompleteState,
    wgsl_checker: LiveWgslChecker,
    compiler_diagnostics: Vec<CompilerDiagnostic>,
    diagnostics: Vec<CompilerDiagnostic>,
    pending_jump: Option<(usize, usize)>,
    highlighted_line: Option<usize>,

    // Toolchain & compiler
    toolchain_status: ToolchainStatus,
    compiler_config: CompilerConfig,
    build_worker: Option<BuildWorker>,
    build_tx: Sender<BuildEvent>,
    build_rx: Receiver<BuildEvent>,
    build_state: BuildUiState,
    compiler_output: String,
    sketch_logs: VecDeque<String>,
    sketch_generation: u64,
    latest_requested_build_id: u64,
    latest_applied_build_id: u64,
    #[cfg(test)]
    test_build_requests: Option<Vec<(u64, u64, PathBuf)>>,
    #[cfg(test)]
    test_next_build_id: u64,
    output_state: OutputPaneState,

    // File watcher
    watcher: Option<SketchWatcher>,
    watch_tx: Sender<WatchEvent>,
    watch_rx: Receiver<WatchEvent>,

    // Playback & host runner
    active_sketch: Option<ActiveSketch>,
    runtime_error: Option<String>,
    playing: bool,
    loop_playback: bool,
    paused_at_duration: bool,
    last_step_tick: Option<Instant>,
    accumulator: Duration,
    frame_timestamps: VecDeque<Instant>,
    last_mouse_pos: Option<(f32, f32)>,
    canvas_pointer_down: bool,

    // GIF export & preview
    export_fps: u16,
    export_frames: u64,
    gif_exporting: bool,
    gif_export_error: Option<String>,
    gif_tx: Sender<GifExportEvent>,
    gif_rx: Receiver<GifExportEvent>,
    gif_opt_tx: Sender<GifOptimizeEvent>,
    gif_opt_rx: Receiver<GifOptimizeEvent>,
    gif_opt_in_flight: bool,
    gif_opt_pending: Option<GifOptimizeJob>,
    gif_preview: Option<ExportedGifPreview>,
    gif_preview_open: bool,
    pending_auto_export_gif: Option<PathBuf>,

    // Local AI Coach (opt-in, off by default; hidden when `--no-ai` or `ai=off`)
    coach_allowed: bool,
    coach: CoachPaneState,
    coach_sidecar: Option<LlamaSidecar>,
    coach_opencode_session: SharedOpenCodeSession,
    coach_tx: Sender<CoachEvent>,
    coach_rx: Receiver<CoachEvent>,

    // Desktop auto-updater (signed GitHub Releases)
    update_config: UpdateConfig,
    update_ui: UpdateUiState,
    update_tx: Sender<UpdateEvent>,
    update_rx: Receiver<UpdateEvent>,
    no_update_check: bool,
    update_check_in_flight: bool,
    last_focus_update_check: Option<u64>,
    last_update_check_attempt: Option<u64>,
    prev_window_focused: Option<bool>,
    prev_window_visible: Option<bool>,
}

impl EditorApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_path: Option<PathBuf>) -> Self {
        Self::with_options(
            cc,
            LaunchOptions {
                initial_path,
                auto_export_gif: None,
                no_ai: false,
                no_update_check: false,
            },
        )
    }

    pub fn with_options(cc: &eframe::CreationContext<'_>, options: LaunchOptions) -> Self {
        install_embedded_font(&cc.egui_ctx);

        let mut settings = EditorSettings::load();
        let dark_mode = settings
            .dark_mode
            .unwrap_or_else(|| cc.egui_ctx.global_style().visuals.dark_mode);
        let palette = apply_theme(&cc.egui_ctx, dark_mode);

        let coach_allowed = options.coach_allowed(&settings);
        let bundled_llama_path = discover_llama_server();
        let detected_gpu_vram_mib = if let Some(llama_bin) = bundled_llama_path.as_deref() {
            let app_ver = env!("CARGO_PKG_VERSION");
            if let Some(cached) = settings.cached_gpu_vram_mib(app_ver) {
                cached
            } else {
                let detected = detect_llama_max_gpu_vram_mib(llama_bin);
                settings.ai_gpu_vram_mib = Some(detected.unwrap_or(0));
                settings.ai_gpu_vram_app_version = Some(app_ver.to_string());
                let _ = settings.save();
                detected
            }
        } else {
            None
        };
        let initial_engine = resolve_coach_engine(settings.ai_engine, bundled_llama_path.is_some());
        let models_dir = default_models_dir();
        let detected_system_ram_gb = detect_system_ram_gb();
        let initial_builtin_model = resolve_initial_builtin_model_for_ram(
            settings.ai_builtin_model.as_deref(),
            &models_dir,
            detected_system_ram_gb,
        )
        .id
        .to_string();
        let mut coach = CoachPaneState {
            opted_in: settings.ai_opted_in,
            bundled_llama_path,
            models_dir,
            engine: initial_engine,
            draft_engine: initial_engine,
            builtin_model_id: initial_builtin_model.clone(),
            draft_builtin_model_id: initial_builtin_model,
            experimental_models: settings.ai_experimental_models,
            detected_gpu_vram_mib,
            detected_system_ram_gb,
            endpoint: settings
                .ai_endpoint
                .clone()
                .unwrap_or_else(|| DEFAULT_COACH_ENDPOINT.to_string()),
            model: settings
                .ai_model
                .clone()
                .unwrap_or_else(|| DEFAULT_COACH_MODEL.to_string()),
            trusted_remote_hosts: settings
                .ai_trusted_hosts
                .iter()
                .map(|h| h.trim().to_ascii_lowercase())
                .filter(|h| !h.is_empty())
                .collect(),
            cf_access_host: settings.ai_cf_access_host.clone(),
            cf_access_client_id: settings.ai_cf_access_client_id.clone().unwrap_or_default(),
            cf_access_client_secret: settings
                .ai_cf_access_client_secret
                .clone()
                .unwrap_or_default(),
            cli_tool: settings.ai_cli_tool.unwrap_or_default(),
            draft_cli_tool: settings.ai_cli_tool.unwrap_or_default(),
            cli_model: settings.ai_cli_model.clone().unwrap_or_default(),
            draft_cli_model: settings.ai_cli_model.clone().unwrap_or_default(),
            cli_binary_override: settings.ai_cli_path.clone(),
            draft_cli_binary_override: settings
                .ai_cli_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            cli_cloud_opted_in: settings.ai_cli_cloud_opted_in,
            cli_agent_mode: settings.ai_cli_agent_mode,
            ..CoachPaneState::default()
        };
        coach.draft_endpoint = coach.endpoint.clone();
        coach.draft_model = coach.model.clone();
        coach.draft_cf_access_client_id = coach.cf_access_client_id.clone();
        coach.draft_cf_access_client_secret = coach.cf_access_client_secret.clone();
        coach.refresh_downloaded_models();

        let mut plugins = PluginRegistry::default();
        plugins.register_plugin(&SyntaxPlugin);
        plugins.register_plugin(&AutocompletePlugin);
        plugins.register_plugin(&ExplorerPlugin);
        plugins.register_plugin(&OutputPlugin);
        plugins.register_plugin(&GifExportPlugin);
        if coach_allowed {
            plugins.register_plugin(&CoachPlugin);
        }

        let (build_tx, build_rx) = mpsc::channel();
        let (watch_tx, watch_rx) = mpsc::channel();
        let (gif_tx, gif_rx) = mpsc::channel();
        let (gif_opt_tx, gif_opt_rx) = mpsc::channel();
        let (coach_tx, coach_rx) = mpsc::channel();
        let (update_tx, update_rx) = mpsc::channel();

        let update_config = UpdateConfig::runtime();
        spawn_cleanup_stale_backup_on_launch();

        let toolchain_status = ToolchainResolver::discover().resolve();
        let compiler_config = CompilerConfig::default();
        let bundled_assets_dir = materialize_bundled_assets(&compiler_config.cache_root).ok();

        let user_sketches = settings
            .my_sketches_dir
            .as_deref()
            .map(list_user_sketches)
            .unwrap_or_default();

        let build_worker = toolchain_status.toolchain().cloned().map(|tc| {
            let ctx_clone = cc.egui_ctx.clone();
            BuildWorker::spawn(tc, compiler_config.clone(), build_tx.clone(), move || {
                ctx_clone.request_repaint();
            })
        });

        let default_untitled_path = default_sketch_path();

        let mut app = Self {
            dark_mode,
            palette,
            plugins,
            focused_pane: FocusedPane::Code,
            request_code_focus: false,
            help_open: false,
            document: None,
            default_untitled_path,
            default_untitled_confirmed: false,
            last_window_title: String::new(),
            code: DEFAULT_SKETCH_SOURCE.to_string(),
            last_disk_contents: DEFAULT_SKETCH_SOURCE.to_string(),
            dirty: false,
            pending_external_contents: None,
            io_error: None,
            cursor_line_col: (1, 1),
            settings,
            sidebar_open: false,
            explorer_state: ExplorerState::default(),
            user_sketches,
            bundled_assets_dir,
            syntax_enabled: true,
            highlighter: RustSyntaxHighlighter::default(),
            autocomplete: AutocompleteState::default(),
            wgsl_checker: LiveWgslChecker::default(),
            compiler_diagnostics: Vec::new(),
            diagnostics: Vec::new(),
            pending_jump: None,
            highlighted_line: None,
            toolchain_status,
            compiler_config,
            build_worker,
            build_tx,
            build_rx,
            build_state: BuildUiState::Idle,
            compiler_output: String::new(),
            sketch_logs: VecDeque::new(),
            sketch_generation: 0,
            latest_requested_build_id: 0,
            latest_applied_build_id: 0,
            #[cfg(test)]
            test_build_requests: None,
            #[cfg(test)]
            test_next_build_id: 1,
            output_state: OutputPaneState::default(),
            watcher: None,
            watch_tx,
            watch_rx,
            active_sketch: None,
            runtime_error: None,
            playing: true,
            loop_playback: true,
            paused_at_duration: false,
            last_step_tick: None,
            accumulator: Duration::ZERO,
            frame_timestamps: VecDeque::new(),
            last_mouse_pos: None,
            canvas_pointer_down: false,
            export_fps: DEFAULT_EXPORT_FPS,
            export_frames: DEFAULT_EXPORT_FRAMES,
            gif_exporting: false,
            gif_export_error: None,
            gif_tx,
            gif_rx,
            gif_opt_tx,
            gif_opt_rx,
            gif_opt_in_flight: false,
            gif_opt_pending: None,
            gif_preview: None,
            gif_preview_open: false,
            pending_auto_export_gif: options.auto_export_gif,
            coach_allowed,
            coach,
            coach_sidecar: None,
            coach_opencode_session: new_shared_opencode_session(),
            coach_tx,
            coach_rx,
            update_config,
            update_ui: UpdateUiState::default(),
            update_tx,
            update_rx,
            no_update_check: options.no_update_check,
            update_check_in_flight: false,
            last_focus_update_check: None,
            last_update_check_attempt: None,
            prev_window_focused: None,
            prev_window_visible: None,
        };

        app.maybe_trigger_update_check(UpdateCheckTrigger::Start, &cc.egui_ctx);

        let target_path = resolve_startup_file(
            options.initial_path,
            app.settings.last_open_file.as_deref(),
            &app.default_untitled_path,
        )
        .or_else(|| ensure_default_sketch_file().ok());
        if let Some(path) = target_path {
            app.open_file_inner(path, &cc.egui_ctx, false);
        }
        app.sync_window_title(&cc.egui_ctx);

        app
    }

    fn is_read_only(&self) -> bool {
        matches!(self.document, Some(DocumentSource::ReadOnlyExample(_)))
    }

    fn active_user_path(&self) -> Option<&Path> {
        match &self.document {
            Some(DocumentSource::UserFile(p)) => Some(p.as_path()),
            _ => None,
        }
    }

    fn active_example(&self) -> Option<&'static BundledExample> {
        match self.document {
            Some(DocumentSource::ReadOnlyExample(ex)) => Some(ex),
            _ => None,
        }
    }

    fn current_sketch_stem(&self) -> String {
        match &self.document {
            Some(DocumentSource::UserFile(p)) => p
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "sketch".to_string()),
            Some(DocumentSource::ReadOnlyExample(ex)) => ex.id.to_string(),
            None => "sketch".to_string(),
        }
    }

    fn invert_theme(&mut self, ctx: &egui::Context) {
        self.dark_mode = !self.dark_mode;
        self.palette = apply_theme(ctx, self.dark_mode);
        self.settings.dark_mode = Some(self.dark_mode);
        let _ = self.settings.save();
    }

    fn recheck_toolchain(&mut self, ctx: &egui::Context) {
        self.toolchain_status = ToolchainResolver::discover().resolve();
        self.sketch_generation = self.sketch_generation.wrapping_add(1);
        self.latest_requested_build_id = 0;
        self.latest_applied_build_id = 0;
        self.build_worker = self.toolchain_status.toolchain().cloned().map(|tc| {
            let ctx_clone = ctx.clone();
            BuildWorker::spawn(
                tc,
                self.compiler_config.clone(),
                self.build_tx.clone(),
                move || {
                    ctx_clone.request_repaint();
                },
            )
        });
        if self.build_worker.is_some() {
            self.trigger_current_build();
        }
    }

    fn refresh_merged_diagnostics(&mut self) {
        self.diagnostics =
            merge_diagnostics(&self.compiler_diagnostics, self.wgsl_checker.diagnostics());
    }

    fn poll_wgsl_validation(&mut self, ctx: &egui::Context) {
        let prev_len = self.wgsl_checker.diagnostics().len();
        let prev_snapshot = self.wgsl_checker.diagnostics().to_vec();
        if let Some(remaining) = self.wgsl_checker.poll(&self.code, Instant::now()) {
            ctx.request_repaint_after(remaining.max(Duration::from_millis(16)));
            return;
        }
        if prev_len != self.wgsl_checker.diagnostics().len()
            || prev_snapshot != self.wgsl_checker.diagnostics()
        {
            self.refresh_merged_diagnostics();
        }
    }

    /// Shared entry point for every sketch-loading path (file open, Explorer,
    /// templates, [NEW], Save As switch, examples, startup). Invalidates any
    /// in-flight build, resets the live runtime and preview, loads the normalized
    /// text cleanly, and immediately triggers a background compile and run.
    fn load_sketch(
        &mut self,
        document: DocumentSource,
        raw_contents: String,
        ctx: Option<&egui::Context>,
    ) {
        let contents = raw_contents.replace("\r\n", "\n");

        self.sketch_generation = self.sketch_generation.wrapping_add(1);
        self.latest_requested_build_id = 0;
        self.latest_applied_build_id = 0;
        if let Some(worker) = &self.build_worker {
            worker.cancel_pending();
        }

        // Reset live runtime, preview texture, playback, and previous build/error state.
        self.active_sketch = None;
        self.canvas_pointer_down = false;
        self.runtime_error = None;
        self.playing = true;
        self.paused_at_duration = false;
        self.last_step_tick = None;
        self.accumulator = Duration::ZERO;
        self.frame_timestamps.clear();
        self.sketch_logs.clear();
        self.compiler_output.clear();
        self.gif_export_error = None;
        self.build_state = BuildUiState::Idle;

        self.io_error = None;
        self.code = contents.clone();
        self.last_disk_contents = contents;
        self.dirty = false;
        self.pending_external_contents = None;
        self.default_untitled_confirmed = false;
        self.autocomplete.close();
        self.autocomplete.close_doc_popup();
        self.compiler_diagnostics.clear();
        self.wgsl_checker.clear();
        self.wgsl_checker.check_now(&self.code);
        self.refresh_merged_diagnostics();
        self.pending_jump = None;
        self.highlighted_line = None;
        self.cursor_line_col = (1, 1);
        self.output_state.selected_idx = 0;

        self.cancel_active_coach_request();
        match &document {
            DocumentSource::UserFile(path) => {
                self.coach
                    .set_active_sketch(format!("file:{}", path.display()));
                if let Some(ctx) = ctx {
                    self.install_watcher(path.clone(), ctx);
                } else {
                    self.watcher = None;
                }
            }
            DocumentSource::ReadOnlyExample(example) => {
                self.watcher = None;
                self.coach
                    .set_active_sketch(format!("example:{}", example.id));
            }
        }
        self.document = Some(document);
        self.trigger_current_build();
    }

    fn open_file(&mut self, path: PathBuf, ctx: &egui::Context) {
        self.open_file_inner(path, ctx, true);
    }

    fn open_file_inner(&mut self, path: PathBuf, ctx: &egui::Context, persist_last_open: bool) {
        match fs::read_to_string(&path) {
            Ok(raw_contents) => {
                self.load_sketch(
                    DocumentSource::UserFile(path.clone()),
                    raw_contents,
                    Some(ctx),
                );
                if persist_last_open {
                    self.record_last_open_file(&path);
                }
            }
            Err(e) => {
                self.io_error = Some(format!("Could not open {}: {e}", path.display()));
                self.output_state.open = true;
            }
        }
    }

    fn record_last_open_file(&mut self, path: &Path) {
        let next = if paths_match(path, &self.default_untitled_path) {
            None
        } else {
            Some(path.to_path_buf())
        };
        if self.settings.last_open_file != next {
            self.settings.last_open_file = next;
            let _ = self.settings.save();
        }
    }

    fn sync_window_title(&mut self, ctx: &egui::Context) {
        let title = format_window_title(self.document.as_ref(), self.dirty);
        if title != self.last_window_title {
            self.last_window_title = title.clone();
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
        }
    }

    fn open_example(&mut self, example: &'static BundledExample) {
        self.load_sketch(
            DocumentSource::ReadOnlyExample(example),
            example.source.to_string(),
            None,
        );
    }

    fn pick_my_sketches_folder(&mut self) -> Option<PathBuf> {
        let mut dialog = rfd::FileDialog::new().set_title("Choose My Sketches Folder");
        if let Some(current) = &self.settings.my_sketches_dir {
            if current.is_dir() {
                dialog = dialog.set_directory(current);
            }
        }
        let picked = dialog.pick_folder()?;
        self.settings.my_sketches_dir = Some(picked.clone());
        if let Err(e) = self.settings.save() {
            self.io_error = Some(format!("Could not save settings: {e}"));
        }
        self.refresh_user_sketches();
        Some(picked)
    }

    fn ensure_my_sketches_dir(&mut self) -> Option<PathBuf> {
        if let Some(dir) = &self.settings.my_sketches_dir {
            if dir.is_dir() {
                return Some(dir.clone());
            }
        }
        self.pick_my_sketches_folder()
    }

    fn refresh_user_sketches(&mut self) {
        self.user_sketches = self
            .settings
            .my_sketches_dir
            .as_deref()
            .map(list_user_sketches)
            .unwrap_or_default();
    }

    fn duplicate_example_to_my_sketches(
        &mut self,
        example: &'static BundledExample,
        ctx: &egui::Context,
    ) {
        let Some(dest_dir) = self.ensure_my_sketches_dir() else {
            return;
        };
        match duplicate_example_to_dir(example, &dest_dir, None) {
            Ok(path) => {
                self.refresh_user_sketches();
                self.open_file(path, ctx);
                self.focused_pane = FocusedPane::Code;
                self.request_code_focus = true;
            }
            Err(e) => {
                self.io_error = Some(format!("Failed to duplicate '{}': {e}", example.id));
            }
        }
    }

    fn create_from_template(&mut self, template: &'static BundledTemplate, ctx: &egui::Context) {
        let Some(dest_dir) = self.ensure_my_sketches_dir() else {
            return;
        };
        match create_sketch_from_template(template, &dest_dir, None) {
            Ok(path) => {
                self.refresh_user_sketches();
                self.open_file(path, ctx);
                self.focused_pane = FocusedPane::Code;
                self.request_code_focus = true;
            }
            Err(e) => {
                self.io_error = Some(format!(
                    "Failed to create sketch from '{}': {e}",
                    template.title
                ));
            }
        }
    }

    fn install_watcher(&mut self, path: PathBuf, ctx: &egui::Context) {
        let ctx_clone = ctx.clone();
        match SketchWatcher::start(path, self.watch_tx.clone(), move || {
            ctx_clone.request_repaint();
        }) {
            Ok(w) => self.watcher = Some(w),
            Err(e) => {
                self.watcher = None;
                self.io_error = Some(format!("File watcher unavailable: {e}"));
            }
        }
    }

    fn save_current_file(&mut self, ctx: &egui::Context) {
        if self.is_read_only() {
            return;
        }
        if should_save_prompt_for_path(
            self.active_user_path(),
            Some(&self.default_untitled_path),
            self.default_untitled_confirmed,
        ) {
            self.save_as_current_file(ctx);
            return;
        }
        let Some(path) = self.active_user_path().map(Path::to_path_buf) else {
            return;
        };

        match fs::write(&path, &self.code) {
            Ok(()) => {
                self.io_error = None;
                self.last_disk_contents = self.code.clone();
                self.dirty = false;
                self.pending_external_contents = None;
                self.refresh_user_sketches();
                self.trigger_current_build();
            }
            Err(e) => {
                self.io_error = Some(format!("Failed to save {}: {e}", path.display()));
                self.output_state.open = true;
            }
        }
    }

    fn save_as_current_file(&mut self, ctx: &egui::Context) {
        let default_dir = default_sketches_dir();
        let _ = fs::create_dir_all(&default_dir);

        let suggested_name = suggested_save_as_file_name(self.document.as_ref());
        let mut dialog = rfd::FileDialog::new()
            .set_title("Save Sketch As")
            .add_filter("Rust sketch", &["rs"])
            .set_file_name(&suggested_name);

        if let Some(dir) = default_save_as_directory(
            self.active_user_path(),
            &self.default_untitled_path,
            self.settings.my_sketches_dir.as_deref(),
            &default_dir,
        ) {
            dialog = dialog.set_directory(dir);
        }

        let Some(raw_path) = dialog.save_file() else {
            return;
        };
        let dest_path = ensure_rs_extension(raw_path);
        self.write_and_switch_to_path(dest_path, ctx);
    }

    fn write_and_switch_to_path(&mut self, dest_path: PathBuf, ctx: &egui::Context) {
        if let Err(e) = fs::write(&dest_path, &self.code) {
            self.io_error = Some(format!("Failed to save {}: {e}", dest_path.display()));
            self.output_state.open = true;
            return;
        }

        let saved_over_default = paths_match(&dest_path, &self.default_untitled_path);
        let saved_code = self.code.clone();
        self.load_sketch(
            DocumentSource::UserFile(dest_path.clone()),
            saved_code,
            Some(ctx),
        );
        self.default_untitled_confirmed = saved_over_default;
        self.record_last_open_file(&dest_path);
        self.refresh_user_sketches();
    }

    fn open_file_dialog(&mut self, ctx: &egui::Context) {
        let mut dialog = rfd::FileDialog::new().add_filter("Rust sketch", &["rs"]);
        if let Some(dir) = &self.settings.my_sketches_dir {
            if dir.is_dir() {
                dialog = dialog.set_directory(dir);
            }
        } else if let Some(parent) = self
            .active_user_path()
            .and_then(Path::parent)
            .filter(|p| p.is_dir())
        {
            dialog = dialog.set_directory(parent);
        } else {
            let default_dir = default_sketches_dir();
            if default_dir.is_dir() {
                dialog = dialog.set_directory(default_dir);
            }
        }
        if let Some(path) = dialog.pick_file() {
            self.open_file(path, ctx);
        }
    }

    fn new_sketch_action(&mut self, ctx: &egui::Context) {
        if let Some(minimal) = BUNDLED_TEMPLATES.first() {
            if self
                .settings
                .my_sketches_dir
                .as_ref()
                .is_some_and(|d| d.is_dir())
            {
                self.create_from_template(minimal, ctx);
                return;
            }
        }
        let default_dir = default_sketches_dir();
        let _ = fs::create_dir_all(&default_dir);
        let mut dialog = rfd::FileDialog::new()
            .set_title("New Sketch")
            .add_filter("Rust sketch", &["rs"])
            .set_file_name("my_sketch.rs");
        if let Some(dir) = &self.settings.my_sketches_dir {
            if dir.is_dir() {
                dialog = dialog.set_directory(dir);
            }
        } else if default_dir.is_dir() {
            dialog = dialog.set_directory(&default_dir);
        }
        if let Some(raw_path) = dialog.save_file() {
            let path = ensure_rs_extension(raw_path);
            if let Err(e) = fs::write(&path, DEFAULT_SKETCH_SOURCE) {
                self.io_error = Some(format!("Failed to create {}: {e}", path.display()));
                self.output_state.open = true;
                return;
            }
            self.refresh_user_sketches();
            self.open_file(path, ctx);
        }
    }

    fn trigger_current_build(&mut self) {
        let Some(doc) = &self.document else {
            return;
        };

        let (sketch_path, assets_dir) = match doc {
            DocumentSource::UserFile(path) => {
                let assets_dir = path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf();
                (path.clone(), assets_dir)
            }
            DocumentSource::ReadOnlyExample(example) => {
                let sketch_path =
                    match materialize_example_source(&self.compiler_config.cache_root, example) {
                        Ok(p) => p,
                        Err(e) => {
                            self.io_error = Some(format!(
                                "Failed to prepare bundled example '{}': {e}",
                                example.id
                            ));
                            return;
                        }
                    };
                let assets_dir = match &self.bundled_assets_dir {
                    Some(dir) => dir.clone(),
                    None => match materialize_bundled_assets(&self.compiler_config.cache_root) {
                        Ok(dir) => {
                            self.bundled_assets_dir = Some(dir.clone());
                            dir
                        }
                        Err(_) => self.compiler_config.cache_root.clone(),
                    },
                };
                (sketch_path, assets_dir)
            }
        };

        if let Some(worker) = &self.build_worker {
            let request_id = worker.trigger_build(self.sketch_generation, sketch_path, assets_dir);
            self.latest_requested_build_id = request_id;
            self.build_state = BuildUiState::Building;
        } else {
            #[cfg(test)]
            if let Some(log) = &mut self.test_build_requests {
                let request_id = self.test_next_build_id;
                self.test_next_build_id += 1;
                self.latest_requested_build_id = request_id;
                self.build_state = BuildUiState::Building;
                log.push((request_id, self.sketch_generation, sketch_path));
            }
        }
    }

    fn trigger_gif_export(&mut self, ctx: &egui::Context) {
        self.start_gif_preview_export(ctx);
    }

    fn start_gif_preview_export(&mut self, ctx: &egui::Context) {
        if self.gif_exporting {
            return;
        }
        let Some(sketch) = &self.active_sketch else {
            return;
        };

        let (fps, frames) = match sketch.runner.gif_config() {
            Some(cfg) => (cfg.fps.max(1), cfg.frames.max(1)),
            None => (self.export_fps.max(1), self.export_frames.max(1)),
        };
        let default_filename = format!("{}.gif", self.current_sketch_stem());

        self.gif_exporting = true;
        self.gif_export_error = None;
        let wasm_bytes = sketch.wasm_bytes.clone();
        let assets_dir = sketch.assets_dir.clone();
        let tx = self.gif_tx.clone();
        let ctx_clone = ctx.clone();

        thread::Builder::new()
            .name("hipparchia-gif-export".into())
            .spawn(move || {
                let ev = match export_gif_to_preview(
                    &wasm_bytes,
                    &assets_dir,
                    default_filename,
                    fps,
                    frames,
                ) {
                    Ok(preview) => GifExportEvent::Succeeded(Box::new(preview)),
                    Err(err) => GifExportEvent::Failed(err),
                };
                let _ = tx.send(ev);
                ctx_clone.request_repaint();
            })
            .expect("failed to spawn GIF export thread");
    }

    fn save_gif_preview_dialog(&mut self) {
        let Some(preview) = &self.gif_preview else {
            return;
        };

        let default_name = preview.default_filename.clone();
        let mut dialog = rfd::FileDialog::new()
            .add_filter("GIF animation", &["gif"])
            .set_file_name(default_name);
        if let Some(user_path) = self.active_user_path() {
            if let Some(parent) = user_path.parent() {
                if parent.is_dir() {
                    dialog = dialog.set_directory(parent);
                }
            }
        } else if let Some(dir) = &self.settings.my_sketches_dir {
            if dir.is_dir() {
                dialog = dialog.set_directory(dir);
            }
        }

        let Some(save_path) = dialog.save_file() else {
            return;
        };

        self.save_gif_preview_to_path(&save_path);
    }

    fn save_gif_preview_to_path(&mut self, save_path: &Path) {
        let Some(preview) = &mut self.gif_preview else {
            return;
        };
        match save_gif_preview_to_file(preview, save_path) {
            Ok(()) => {
                self.gif_export_error = None;
            }
            Err(err) => {
                self.gif_export_error = Some(err);
                self.output_state.open = true;
            }
        }
    }

    fn start_gif_export_to_path(&mut self, save_path: PathBuf, ctx: &egui::Context) {
        if self.gif_exporting {
            return;
        }
        let Some(sketch) = &self.active_sketch else {
            return;
        };

        let (fps, frames) = match sketch.runner.gif_config() {
            Some(cfg) => (cfg.fps.max(1), cfg.frames.max(1)),
            None => (self.export_fps.max(1), self.export_frames.max(1)),
        };

        self.gif_exporting = true;
        self.gif_export_error = None;
        let wasm_bytes = sketch.wasm_bytes.clone();
        let assets_dir = sketch.assets_dir.clone();
        let tx = self.gif_tx.clone();
        let ctx_clone = ctx.clone();

        thread::Builder::new()
            .name("hipparchia-gif-export".into())
            .spawn(move || {
                let ev = match export_gif_to_file(&wasm_bytes, &assets_dir, &save_path, fps, frames)
                {
                    Ok(preview) => GifExportEvent::Succeeded(Box::new(preview)),
                    Err(err) => GifExportEvent::Failed(err),
                };
                let _ = tx.send(ev);
                ctx_clone.request_repaint();
            })
            .expect("failed to spawn GIF export thread");
    }

    fn jump_diagnostic(&mut self, forward: bool) {
        if self.diagnostics.is_empty() {
            return;
        }
        let len = self.diagnostics.len();
        self.output_state.selected_idx = if forward {
            (self.output_state.selected_idx + 1) % len
        } else {
            (self.output_state.selected_idx + len - 1) % len
        };
        if let Some(d) = self.diagnostics.get(self.output_state.selected_idx) {
            self.pending_jump = Some((d.line_start, d.column_start));
            self.highlighted_line = Some(d.line_start);
            self.focused_pane = FocusedPane::Code;
        }
    }

    fn toggle_play(&mut self, ctx: &egui::Context) {
        if self.active_sketch.is_none() {
            return;
        }
        let finished = self
            .active_sketch
            .as_ref()
            .is_some_and(|s| s.runner.should_exit());
        if !self.playing && (self.runtime_error.is_some() || finished) {
            self.restart_sketch(ctx);
            if self.runtime_error.is_none() && !self.paused_at_duration {
                self.playing = true;
            }
        } else {
            self.playing = !self.playing;
            self.paused_at_duration = false;
            if self.playing {
                self.last_step_tick = Some(Instant::now());
            } else {
                self.last_step_tick = None;
            }
        }
    }

    fn toggle_loop(&mut self) {
        self.loop_playback = !self.loop_playback;
        if self.loop_playback && self.paused_at_duration {
            self.paused_at_duration = false;
            self.playing = true;
            self.last_step_tick = Some(Instant::now());
        }
    }

    fn poll_gif_events(&mut self) {
        while let Ok(ev) = self.gif_rx.try_recv() {
            self.gif_exporting = false;
            match ev {
                GifExportEvent::Succeeded(preview) => {
                    self.gif_export_error = None;
                    self.gif_opt_pending = None;
                    self.gif_preview = Some(*preview);
                    self.gif_preview_open = true;
                }
                GifExportEvent::Failed(err) => {
                    self.gif_export_error = Some(err);
                    self.output_state.open = true;
                }
            }
        }
    }

    fn schedule_gif_optimize(&mut self, action: GifPreviewAction, ctx: &egui::Context) {
        let Some(preview) = &mut self.gif_preview else {
            return;
        };
        if preview.raw_frames.is_none() {
            return;
        }
        preview.optimize_generation = preview.optimize_generation.wrapping_add(1);
        let generation = preview.optimize_generation;
        preview.reencoding = true;

        let job = match action {
            GifPreviewAction::Reencode(options) => GifOptimizeJob::Encode {
                generation,
                options,
            },
            GifPreviewAction::FitTargetSize {
                base_options,
                target_bytes,
            } => GifOptimizeJob::FitTarget {
                generation,
                base_options,
                target_bytes,
            },
            GifPreviewAction::Save => return,
        };

        if self.gif_opt_in_flight {
            self.gif_opt_pending = Some(job);
        } else {
            self.spawn_gif_optimize_job(job, ctx);
        }
    }

    fn spawn_gif_optimize_job(&mut self, job: GifOptimizeJob, ctx: &egui::Context) {
        let Some(raw_frames) = self.gif_preview.as_ref().and_then(|p| p.raw_frames.clone()) else {
            return;
        };
        self.gif_opt_in_flight = true;
        let tx = self.gif_opt_tx.clone();
        let ctx_clone = ctx.clone();

        thread::Builder::new()
            .name("hipparchia-gif-optimize".into())
            .spawn(move || {
                let ev = match job {
                    GifOptimizeJob::Encode {
                        generation,
                        options,
                    } => match reencode_gif_preview(&raw_frames, &options) {
                        Ok((bytes, width, height, frames)) => GifOptimizeEvent::Encoded {
                            generation,
                            options,
                            bytes,
                            width,
                            height,
                            frames,
                            target_status: None,
                        },
                        Err(error) => GifOptimizeEvent::Failed { generation, error },
                    },
                    GifOptimizeJob::FitTarget {
                        generation,
                        base_options,
                        target_bytes,
                    } => {
                        match fit_gif_preview_to_target(&raw_frames, &base_options, target_bytes) {
                            Ok((res, width, height, frames)) => GifOptimizeEvent::Encoded {
                                generation,
                                options: res.options,
                                bytes: res.bytes,
                                width,
                                height,
                                frames,
                                target_status: Some((res.fits, res.summary)),
                            },
                            Err(error) => GifOptimizeEvent::Failed { generation, error },
                        }
                    }
                };
                let _ = tx.send(ev);
                ctx_clone.request_repaint();
            })
            .expect("failed to spawn GIF optimize thread");
    }

    fn poll_gif_optimize_events(&mut self, ctx: &egui::Context) {
        while let Ok(ev) = self.gif_opt_rx.try_recv() {
            self.gif_opt_in_flight = false;
            match ev {
                GifOptimizeEvent::Encoded {
                    generation,
                    options,
                    bytes,
                    width,
                    height,
                    frames,
                    target_status,
                } => {
                    if let Some(preview) = &mut self.gif_preview {
                        if generation == preview.optimize_generation {
                            preview.apply_reencoded(
                                options,
                                bytes,
                                width,
                                height,
                                frames,
                                target_status,
                            );
                            preview.reencoding = false;
                            self.gif_export_error = None;
                        }
                    }
                }
                GifOptimizeEvent::Failed { generation, error } => {
                    if let Some(preview) = &mut self.gif_preview {
                        if generation == preview.optimize_generation {
                            preview.reencoding = false;
                            self.gif_export_error = Some(error);
                            self.output_state.open = true;
                        }
                    }
                }
            }
            if let Some(pending) = self.gif_opt_pending.take() {
                self.spawn_gif_optimize_job(pending, ctx);
            }
        }
    }

    fn ensure_builtin_llama_probed(&mut self) {
        let Some(binary_path) = self.coach.bundled_llama_path.as_deref() else {
            return;
        };
        let probe = probe_llama_server_cached(binary_path);
        self.coach.bundled_llama_error = probe.unavailable_message().map(str::to_string);
    }

    fn toggle_coach(&mut self, ctx: &egui::Context) {
        if !self.coach_allowed {
            return;
        }
        if self.coach.open {
            self.close_coach();
            return;
        }
        self.ensure_builtin_llama_probed();
        if !self.coach.opted_in {
            self.coach.draft_engine = self.coach.engine;
            self.coach.draft_builtin_model_id = self.coach.builtin_model_id.clone();
            self.coach.draft_endpoint = self.coach.endpoint.clone();
            self.coach.draft_model = self.coach.model.clone();
            self.coach.draft_cf_access_client_id = self.coach.cf_access_client_id.clone();
            self.coach.draft_cf_access_client_secret = self.coach.cf_access_client_secret.clone();
            self.coach.draft_cli_tool = self.coach.cli_tool;
            self.coach.draft_cli_model = self.coach.cli_model.clone();
            self.coach.draft_cli_binary_override = self
                .coach
                .cli_binary_override
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            self.coach.pending_remote_confirm = None;
            self.coach.opt_in_error = None;
            self.coach.refresh_downloaded_models();
            self.coach
                .refresh_disk_space_check(&self.coach.draft_builtin_model_id.clone());
            self.coach.opt_in_dialog_open = true;
            return;
        }
        self.coach.open = true;
        self.activate_coach_engine(ctx);
    }

    fn close_coach(&mut self) {
        self.cancel_active_coach_request();
        self.cancel_active_coach_download();
        self.stop_coach_sidecar();
        reset_opencode_session(&self.coach_opencode_session);
        self.coach.open = false;
    }

    fn activate_coach_engine(&mut self, ctx: &egui::Context) {
        if !self.coach_allowed || !self.coach.open {
            return;
        }
        match self.coach.engine {
            CoachEngine::BuiltIn => {
                reset_opencode_session(&self.coach_opencode_session);
                self.coach.server_error = None;
                self.ensure_builtin_llama_probed();
                if let Some(err) = self.coach.bundled_llama_error.clone() {
                    self.stop_coach_sidecar();
                    self.coach.sidecar_error = Some(err);
                    return;
                }
                self.coach.refresh_downloaded_models();
                self.coach
                    .refresh_disk_space_check(&self.coach.builtin_model_id.clone());
                let model = resolve_builtin_model(Some(&self.coach.builtin_model_id));
                if is_model_downloaded(&self.coach.models_dir, model) {
                    self.start_coach_sidecar(ctx);
                } else {
                    self.stop_coach_sidecar();
                }
            }
            CoachEngine::External => {
                reset_opencode_session(&self.coach_opencode_session);
                self.stop_coach_sidecar();
                self.refresh_coach_models(ctx);
            }
            CoachEngine::CliAgent => {
                self.stop_coach_sidecar();
                self.coach.server_error = None;
                self.probe_cli_agent(ctx);
            }
        }
    }

    fn probe_cli_agent(&mut self, ctx: &egui::Context) {
        if !self.coach_allowed || !self.coach.open || self.coach.engine != CoachEngine::CliAgent {
            return;
        }
        self.coach.cli_probe_id = self.coach.cli_probe_id.wrapping_add(1);
        let probe_id = self.coach.cli_probe_id;
        self.coach.cli_probing = true;
        let tool = self.coach.cli_tool;
        let explicit_override = self.coach.cli_binary_override.clone();
        let tx = self.coach_tx.clone();
        let ctx_clone = ctx.clone();
        spawn_probe_cli_tool(probe_id, tool, explicit_override, tx, move || {
            ctx_clone.request_repaint();
        });
    }

    /// Replaces the buffer with Coach-verified code as one undo step (Cmd/Ctrl+Z restores
    /// the previous buffer), then saves user files like `[APPLY]` always has.
    fn apply_coach_code(&mut self, new_code: String, ctx: &egui::Context) {
        if self.is_read_only() {
            return;
        }
        replace_code_with_undo(ctx, &mut self.code, new_code);
        self.dirty = self.code != self.last_disk_contents;
        self.wgsl_checker.check_now(&self.code);
        self.refresh_merged_diagnostics();
        self.focused_pane = FocusedPane::Code;
        self.request_code_focus = true;
        if self.active_user_path().is_some() {
            self.save_current_file(ctx);
        }
    }

    fn cancel_active_coach_request(&mut self) {
        if let Some(flag) = self.coach.cancel_flag.take() {
            flag.store(true, Ordering::Relaxed);
        }
        self.coach.active_request_id = self.coach.active_request_id.wrapping_add(1);
        self.coach.streaming = false;
        self.coach.verifying_code = false;
        if let Some(turn) = self.coach.active_turn_mut() {
            turn.streaming = false;
            turn.verifying_code = false;
            mark_agent_turn_cancelled(turn);
            turn.sync_derived();
        }
        self.coach.active_turn_id = None;
    }

    fn cancel_active_coach_download(&mut self) {
        if let Some(flag) = self.coach.download_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
        self.coach.download_id = self.coach.download_id.wrapping_add(1);
        self.coach.downloading_model_id = None;
        self.coach.download_bytes = 0;
        self.coach.download_total = 0;
    }

    fn stop_coach_sidecar(&mut self) {
        if let Some(flag) = self.coach.sidecar_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
        self.coach.sidecar_start_id = self.coach.sidecar_start_id.wrapping_add(1);
        self.coach.sidecar_starting = false;
        self.coach.sidecar_endpoint = None;
        self.coach.sidecar_context_size = None;
        self.coach.sidecar_model_id = None;
        self.coach.sidecar_used_gpu = false;
        self.coach.sidecar_notice = None;
        if let Some(mut sidecar) = self.coach_sidecar.take() {
            sidecar.stop();
        }
    }

    fn start_coach_model_download(&mut self, model_id: &str, ctx: &egui::Context) {
        self.ensure_builtin_llama_probed();
        if let Some(err) = self.coach.bundled_llama_error.clone() {
            self.cancel_active_coach_download();
            self.stop_coach_sidecar();
            self.coach.sidecar_error = Some(err);
            return;
        }
        let model = resolve_builtin_model(Some(model_id));
        self.cancel_active_coach_request();
        self.cancel_active_coach_download();
        self.stop_coach_sidecar();

        self.coach.builtin_model_id = model.id.to_string();
        self.coach.draft_builtin_model_id = model.id.to_string();
        self.coach.download_error = None;
        self.coach.sidecar_error = None;
        self.coach.server_error = None;
        self.coach.downloading_model_id = Some(model.id.to_string());
        self.coach.download_bytes = 0;
        self.coach.download_total = model.size_bytes;

        let download_id = self.coach.download_id;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.coach.download_cancel = Some(Arc::clone(&cancel_flag));

        let tx = self.coach_tx.clone();
        let ctx_clone = ctx.clone();
        spawn_model_download(
            download_id,
            self.coach.models_dir.clone(),
            model,
            cancel_flag,
            tx,
            move || {
                ctx_clone.request_repaint();
            },
        );
    }

    fn start_coach_sidecar(&mut self, ctx: &egui::Context) {
        if !self.coach_allowed || !self.coach.open || self.coach.engine != CoachEngine::BuiltIn {
            return;
        }
        let Some(binary_path) = self.coach.bundled_llama_path.clone() else {
            self.coach.sidecar_error = Some(
                "Bundled llama-server is not present in this build. Switch to 'My own server'."
                    .to_string(),
            );
            return;
        };
        self.ensure_builtin_llama_probed();
        if let Some(err) = self.coach.bundled_llama_error.clone() {
            self.coach.sidecar_error = Some(err);
            return;
        }

        let model = resolve_builtin_model(Some(&self.coach.builtin_model_id));
        let model_path = model_file_path(&self.coach.models_dir, model);
        if !is_model_downloaded(&self.coach.models_dir, model) {
            self.stop_coach_sidecar();
            return;
        }

        // Reuse existing sidecar if already running with this exact model.
        if self.coach.sidecar_model_id.as_deref() == Some(model.id)
            && self
                .coach_sidecar
                .as_mut()
                .is_some_and(LlamaSidecar::is_running)
        {
            return;
        }

        self.stop_coach_sidecar();
        self.coach.sidecar_starting = true;
        self.coach.sidecar_error = None;
        self.coach.server_error = None;

        let start_id = self.coach.sidecar_start_id;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.coach.sidecar_cancel = Some(Arc::clone(&cancel_flag));

        let mut config = SidecarStartConfig::new(binary_path, model_path, model.id.to_string());
        config.gpu_layers = self.settings.ai_gpu_layers;
        let tx = self.coach_tx.clone();
        let ctx_clone = ctx.clone();
        spawn_start_sidecar(
            start_id,
            model.id.to_string(),
            config,
            cancel_flag,
            tx,
            move || {
                ctx_clone.request_repaint();
            },
        );
    }

    fn apply_external_cf_access(
        &mut self,
        endpoint: &str,
        cf_client_id: String,
        cf_client_secret: String,
    ) {
        let host_key = validate_server_endpoint(endpoint).ok().map(|v| v.host_key);
        let id_clean = cf_client_id.trim().to_string();
        let secret_clean = cf_client_secret.trim().to_string();
        if !id_clean.is_empty() && !secret_clean.is_empty() {
            self.coach.cf_access_host = host_key.clone();
            self.coach.cf_access_client_id = id_clean.clone();
            self.coach.cf_access_client_secret = secret_clean.clone();
            self.coach.draft_cf_access_client_id = id_clean.clone();
            self.coach.draft_cf_access_client_secret = secret_clean.clone();
            self.settings.ai_cf_access_host = host_key;
            self.settings.ai_cf_access_client_id = Some(id_clean);
            self.settings.ai_cf_access_client_secret = Some(secret_clean);
        } else {
            self.coach.cf_access_host = None;
            self.coach.cf_access_client_id.clear();
            self.coach.cf_access_client_secret.clear();
            self.coach.draft_cf_access_client_id.clear();
            self.coach.draft_cf_access_client_secret.clear();
            self.settings.ai_cf_access_host = None;
            self.settings.ai_cf_access_client_id = None;
            self.settings.ai_cf_access_client_secret = None;
        }
    }

    fn refresh_coach_models(&mut self, ctx: &egui::Context) {
        if !self.coach_allowed || !self.coach.open || self.coach.engine != CoachEngine::External {
            return;
        }
        let validated = match check_server_endpoint_access(
            &self.coach.endpoint,
            &self.coach.trusted_remote_hosts,
        ) {
            Ok(EndpointAccessCheck::Allowed(v)) => v,
            Ok(EndpointAccessCheck::NeedsConfirmation(v)) => {
                self.coach.models_loading = false;
                self.coach.server_error = None;
                self.coach.pending_remote_confirm = Some(PendingRemoteConfirm {
                    host_key: v.host_key,
                    endpoint: v.base_url,
                    model: self.coach.model.clone(),
                    cf_client_id: self.coach.cf_access_client_id.clone(),
                    cf_client_secret: self.coach.cf_access_client_secret.clone(),
                    from_opt_in: false,
                });
                return;
            }
            Err(err) => {
                self.coach.models_loading = false;
                self.coach.server_error = Some(err);
                return;
            }
        };
        self.coach.endpoint = validated.base_url.clone();
        self.coach.draft_endpoint = validated.base_url.clone();
        self.coach.models_loading = true;
        let endpoint = validated.base_url;
        let trusted_hosts = self.coach.trusted_remote_hosts.clone();
        let cf_auth = self.coach.active_cf_access_auth();
        let tx = self.coach_tx.clone();
        let ctx_clone = ctx.clone();
        spawn_fetch_models(endpoint, trusted_hosts, cf_auth, tx, move || {
            ctx_clone.request_repaint();
        });
    }

    fn submit_coach_request(
        &mut self,
        mode: CoachMode,
        question: String,
        focused_diagnostic: Option<CompilerDiagnostic>,
        ctx: &egui::Context,
    ) {
        if !self.coach_allowed || !self.coach.open {
            return;
        }
        if self.coach.engine == CoachEngine::CliAgent {
            if !self.coach.cli_cloud_opted_in {
                self.coach.server_error = Some(CliAgentError::OptInRequired.to_string());
                return;
            }
            self.cancel_active_coach_request();
            if mode != CoachMode::Ask {
                self.coach.mode = mode;
            }

            let request_id = self.coach.active_request_id;
            let cancel_flag = Arc::new(AtomicBool::new(false));
            self.coach.cancel_flag = Some(Arc::clone(&cancel_flag));
            self.coach.streaming = true;
            self.coach.verifying_code = false;
            self.coach.server_error = None;
            self.coach.request_sketch_source = Some(self.code.clone());

            let user_label = format_user_turn_label(mode, &question, focused_diagnostic.as_ref());
            let history_user_text =
                format_history_user_text(mode, &question, focused_diagnostic.as_ref());
            let history = self.coach.recent_history_for_prompt();

            let retry_question = question.clone();
            let retry_diagnostic = focused_diagnostic.clone();
            let agent_edit = self.coach.uses_agent_edit(mode);
            let prompt_ctx = CoachPromptContext {
                mode,
                question,
                sketch_source: self.code.clone(),
                diagnostics: self.diagnostics.clone(),
                focused_diagnostic,
                history,
            };
            let context_window = self.coach.active_context_window();
            let assembled = if agent_edit {
                assemble_agent_prompt(&prompt_ctx, context_window)
            } else {
                assemble_prompt_with_budget(&prompt_ctx, context_window)
            };
            self.coach.push_turn_with_retry(
                mode,
                user_label,
                history_user_text,
                assembled.retrieved_docs.clone(),
                retry_question,
                retry_diagnostic,
            );

            let toolchain = self.toolchain_status.toolchain().cloned();
            let compiler_config = self.compiler_config.clone();
            let tx = self.coach_tx.clone();
            let ctx_clone = ctx.clone();

            if agent_edit {
                if let Some(turn) = self.coach.active_turn_mut() {
                    turn.agent = Some(AgentTurnState::default());
                    turn.sync_derived();
                }
                let compiler: CandidateCompiler =
                    Arc::new(move |candidate: &str| match toolchain.as_ref() {
                        Some(tc) => check_candidate_sketch(tc, &compiler_config, candidate),
                        None => CandidateCheck::failed(
                            "Rust toolchain not ready; cannot compile the candidate.",
                        ),
                    });
                let toolbox = AgentToolbox {
                    sketch_title: self.current_sketch_stem(),
                    sketch_source: self.code.clone(),
                    unsaved: self.dirty,
                    read_only_example: self.is_read_only(),
                    diagnostics: self.diagnostics.clone(),
                    compiler,
                };
                spawn_cli_agent_edit_request(
                    request_id,
                    self.coach.cli_tool,
                    self.coach.cli_binary_override.clone(),
                    self.coach.cli_cloud_opted_in,
                    self.coach.cli_model.clone(),
                    self.coach.active_sketch_key.clone(),
                    assembled,
                    toolbox,
                    cancel_flag,
                    tx,
                    move || {
                        ctx_clone.request_repaint();
                    },
                );
                return;
            }

            spawn_cli_coach_request(
                request_id,
                self.coach.cli_tool,
                self.coach.cli_binary_override.clone(),
                self.coach.cli_cloud_opted_in,
                self.coach.cli_model.clone(),
                self.coach.active_sketch_key.clone(),
                Arc::clone(&self.coach_opencode_session),
                mode,
                assembled,
                toolchain,
                compiler_config,
                cancel_flag,
                tx,
                move || {
                    ctx_clone.request_repaint();
                },
            );
            return;
        }
        if self.coach.engine == CoachEngine::BuiltIn {
            if let Some(report) = self
                .coach_sidecar
                .as_mut()
                .and_then(LlamaSidecar::check_unexpected_exit)
            {
                self.coach.sidecar_endpoint = None;
                self.coach.sidecar_context_size = None;
                self.coach.sidecar_model_id = None;
                self.coach.sidecar_used_gpu = false;
                self.coach_sidecar = None;
                self.coach.server_error = Some(format_builtin_sidecar_exit_error(&report, None));
                return;
            }
        }
        let Some(raw_endpoint) = self.coach.active_chat_endpoint().map(str::to_string) else {
            self.coach.server_error = Some(
                "Built-in engine is not running yet. Wait for it to finish starting or download a model."
                    .to_string(),
            );
            return;
        };
        let (endpoint, trusted_hosts, cf_auth) = if self.coach.engine == CoachEngine::External {
            match check_server_endpoint_access(&raw_endpoint, &self.coach.trusted_remote_hosts) {
                Ok(EndpointAccessCheck::Allowed(v)) => (
                    v.base_url,
                    self.coach.trusted_remote_hosts.clone(),
                    self.coach.active_cf_access_auth(),
                ),
                Ok(EndpointAccessCheck::NeedsConfirmation(v)) => {
                    self.coach.pending_remote_confirm = Some(PendingRemoteConfirm {
                        host_key: v.host_key,
                        endpoint: v.base_url,
                        model: self.coach.model.clone(),
                        cf_client_id: self.coach.cf_access_client_id.clone(),
                        cf_client_secret: self.coach.cf_access_client_secret.clone(),
                        from_opt_in: false,
                    });
                    return;
                }
                Err(err) => {
                    self.coach.server_error = Some(err);
                    return;
                }
            }
        } else {
            (raw_endpoint, std::collections::HashSet::new(), None)
        };
        let model = self.coach.active_chat_model().to_string();

        self.cancel_active_coach_request();
        if mode != CoachMode::Ask {
            self.coach.mode = mode;
        }

        let request_id = self.coach.active_request_id;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.coach.cancel_flag = Some(Arc::clone(&cancel_flag));
        self.coach.streaming = true;
        self.coach.verifying_code = false;
        self.coach.server_error = None;
        self.coach.request_sketch_source = Some(self.code.clone());

        let user_label = format_user_turn_label(mode, &question, focused_diagnostic.as_ref());
        let history_user_text =
            format_history_user_text(mode, &question, focused_diagnostic.as_ref());
        let history = self.coach.recent_history_for_prompt();

        let retry_question = question.clone();
        let retry_diagnostic = focused_diagnostic.clone();
        let prompt_ctx = CoachPromptContext {
            mode,
            question,
            sketch_source: self.code.clone(),
            diagnostics: self.diagnostics.clone(),
            focused_diagnostic,
            history,
        };
        let context_window = self.coach.active_context_window();
        let assembled = assemble_prompt_with_budget(&prompt_ctx, context_window);
        self.coach.push_turn_with_retry(
            mode,
            user_label,
            history_user_text,
            assembled.retrieved_docs.clone(),
            retry_question,
            retry_diagnostic,
        );

        let toolchain = self.toolchain_status.toolchain().cloned();
        let compiler_config = self.compiler_config.clone();
        let tx = self.coach_tx.clone();
        let ctx_clone = ctx.clone();

        spawn_coach_request(
            request_id,
            self.coach.engine,
            endpoint,
            trusted_hosts,
            cf_auth,
            model,
            mode,
            assembled,
            toolchain,
            compiler_config,
            cancel_flag,
            tx,
            move || {
                ctx_clone.request_repaint();
            },
        );
    }

    fn poll_coach_events(&mut self, ctx: &egui::Context) {
        if !self.coach_allowed {
            while self.coach_rx.try_recv().is_ok() {}
            return;
        }
        while let Ok(ev) = self.coach_rx.try_recv() {
            match ev {
                CoachEvent::ModelsLoaded { endpoint, result } => {
                    if self.coach.engine != CoachEngine::External || endpoint != self.coach.endpoint
                    {
                        continue;
                    }
                    self.coach.models_loading = false;
                    match result {
                        Ok(loaded) => {
                            self.coach.server_error = None;
                            self.coach.external_model_contexts = loaded.context_windows;
                            if !loaded.models.is_empty()
                                && !loaded.models.iter().any(|m| m == &self.coach.model)
                            {
                                // Keep user's model if they typed one, otherwise pick the first available model.
                                if self.coach.model == DEFAULT_COACH_MODEL
                                    || self.coach.model.trim().is_empty()
                                {
                                    self.coach.model = loaded.models[0].clone();
                                    self.coach.draft_model = self.coach.model.clone();
                                }
                            }
                            self.coach.available_models = loaded.models;
                        }
                        Err(err) => {
                            self.coach.available_models.clear();
                            self.coach.external_model_contexts.clear();
                            self.coach.server_error = Some(err);
                        }
                    }
                }
                CoachEvent::DownloadProgress {
                    download_id,
                    model_id,
                    downloaded_bytes,
                    total_bytes,
                } => {
                    if download_id != self.coach.download_id
                        || self.coach.downloading_model_id.as_deref() != Some(model_id.as_str())
                    {
                        continue;
                    }
                    self.coach.download_bytes = downloaded_bytes;
                    self.coach.download_total = total_bytes;
                }
                CoachEvent::DownloadFinished {
                    download_id,
                    model_id,
                    result,
                } => {
                    if download_id != self.coach.download_id {
                        continue;
                    }
                    self.coach.downloading_model_id = None;
                    self.coach.download_cancel = None;
                    self.coach.refresh_downloaded_models();
                    self.coach
                        .refresh_disk_space_check(&self.coach.builtin_model_id.clone());
                    match result {
                        Ok(_) => {
                            self.coach.download_error = None;
                            if self.coach.open
                                && self.coach.engine == CoachEngine::BuiltIn
                                && self.coach.builtin_model_id == model_id
                            {
                                self.start_coach_sidecar(ctx);
                            }
                        }
                        Err(ModelDownloadError::Cancelled) => {
                            self.coach.download_error = None;
                        }
                        Err(err) => {
                            self.coach.download_error = Some(err.to_string());
                        }
                    }
                }
                CoachEvent::SidecarStarted {
                    start_id,
                    model_id,
                    result,
                } => {
                    let stale = start_id != self.coach.sidecar_start_id
                        || !self.coach.open
                        || self.coach.engine != CoachEngine::BuiltIn
                        || self.coach.builtin_model_id != model_id;
                    if stale {
                        if let Ok(mut outcome) = result {
                            outcome.sidecar.stop();
                        }
                        continue;
                    }
                    self.coach.sidecar_starting = false;
                    self.coach.sidecar_cancel = None;
                    match result {
                        Ok(outcome) => {
                            self.coach.sidecar_endpoint = Some(outcome.sidecar.endpoint());
                            self.coach.sidecar_context_size =
                                Some(outcome.sidecar.context_size() as usize);
                            self.coach.sidecar_model_id = Some(model_id);
                            self.coach.sidecar_used_gpu = outcome.used_gpu;
                            self.coach.sidecar_notice = outcome.gpu_fallback_note;
                            self.coach.sidecar_error = None;
                            self.coach.server_error = None;
                            self.coach_sidecar = Some(outcome.sidecar);
                        }
                        Err(err) => {
                            self.coach.sidecar_endpoint = None;
                            self.coach.sidecar_context_size = None;
                            self.coach.sidecar_model_id = None;
                            self.coach.sidecar_error = Some(err);
                        }
                    }
                }
                CoachEvent::CliProbed { probe_id, outcome } => {
                    if probe_id != self.coach.cli_probe_id
                        || self.coach.engine != CoachEngine::CliAgent
                        || outcome.tool != self.coach.cli_tool
                    {
                        continue;
                    }
                    self.coach.cli_probing = false;
                    self.coach.cli_probe = Some(outcome);
                }
                CoachEvent::Delta { request_id, chunk } => {
                    if request_id != self.coach.active_request_id {
                        continue;
                    }
                    if let Some(turn) = self.coach.active_turn_mut() {
                        turn.raw_response.push_str(&chunk);
                        turn.sync_derived();
                    }
                }
                CoachEvent::VerifyingCode { request_id } => {
                    if request_id != self.coach.active_request_id {
                        continue;
                    }
                    self.coach.streaming = false;
                    self.coach.verifying_code = true;
                    if let Some(turn) = self.coach.active_turn_mut() {
                        turn.streaming = false;
                        turn.verifying_code = true;
                        turn.sync_derived();
                    }
                }
                CoachEvent::Finished {
                    request_id,
                    full_text,
                    code_verify,
                } => {
                    if request_id != self.coach.active_request_id {
                        continue;
                    }
                    self.coach.streaming = false;
                    self.coach.verifying_code = false;
                    self.coach.cancel_flag = None;
                    let orig = self
                        .coach
                        .request_sketch_source
                        .as_deref()
                        .unwrap_or(&self.code)
                        .to_string();
                    if let Some(turn) = self.coach.active_turn_mut() {
                        turn.streaming = false;
                        turn.verifying_code = false;
                        if !full_text.is_empty() {
                            turn.raw_response = full_text;
                        }
                        if turn.mode == CoachMode::Code {
                            if let Some(CodeVerifyResult::Verified { code }) = &code_verify {
                                turn.code_diff = Some(format_code_diff_summary(
                                    &turn.raw_response,
                                    &orig,
                                    code,
                                    2,
                                ));
                            }
                        }
                        turn.code_verify = code_verify;
                        turn.sync_derived();
                    }
                    self.coach.active_turn_id = None;
                }
                CoachEvent::Failed { request_id, error } => {
                    if request_id != self.coach.active_request_id {
                        continue;
                    }
                    self.coach.streaming = false;
                    self.coach.verifying_code = false;
                    self.coach.cancel_flag = None;
                    let final_error = if self.coach.engine == CoachEngine::BuiltIn {
                        let lower = error.to_ascii_lowercase();
                        let grace = if lower.contains("timeout") || lower.contains("timed out") {
                            Duration::ZERO
                        } else {
                            Duration::from_millis(60)
                        };
                        if let Some(report) = self
                            .coach_sidecar
                            .as_mut()
                            .and_then(|s| s.check_unexpected_exit_with_grace(grace))
                        {
                            self.coach.sidecar_endpoint = None;
                            self.coach.sidecar_context_size = None;
                            self.coach.sidecar_model_id = None;
                            self.coach.sidecar_used_gpu = false;
                            self.coach_sidecar = None;
                            format_builtin_sidecar_exit_error(&report, Some(&error))
                        } else {
                            error
                        }
                    } else {
                        error
                    };
                    if let Some(turn) = self.coach.active_turn_mut() {
                        turn.streaming = false;
                        turn.verifying_code = false;
                        turn.error = Some(final_error);
                        turn.sync_derived();
                    } else {
                        self.coach.server_error = Some(final_error);
                    }
                    self.coach.active_turn_id = None;
                }
                CoachEvent::Cancelled { request_id } => {
                    if request_id != self.coach.active_request_id {
                        continue;
                    }
                    self.coach.streaming = false;
                    self.coach.verifying_code = false;
                    self.coach.cancel_flag = None;
                    if let Some(turn) = self.coach.active_turn_mut() {
                        turn.streaming = false;
                        turn.verifying_code = false;
                        mark_agent_turn_cancelled(turn);
                        turn.sync_derived();
                    }
                    self.coach.active_turn_id = None;
                }
                CoachEvent::AgentActivity { request_id, line } => {
                    if request_id != self.coach.active_request_id {
                        continue;
                    }
                    if let Some(turn) = self.coach.active_turn_mut() {
                        turn.agent
                            .get_or_insert_with(AgentTurnState::default)
                            .activity
                            .push(line);
                    }
                }
                CoachEvent::AgentFinished {
                    request_id,
                    full_text,
                    staged,
                } => {
                    if request_id != self.coach.active_request_id {
                        continue;
                    }
                    self.coach.streaming = false;
                    self.coach.verifying_code = false;
                    self.coach.cancel_flag = None;
                    let orig = self
                        .coach
                        .request_sketch_source
                        .as_deref()
                        .unwrap_or(&self.code)
                        .to_string();
                    if let Some(turn) = self.coach.active_turn_mut() {
                        apply_agent_outcome(turn, full_text, staged, &orig);
                    }
                    self.coach.active_turn_id = None;
                }
            }
        }
    }

    fn handle_coach_action(&mut self, action: CoachAction, ctx: &egui::Context) {
        match action {
            CoachAction::ConfirmOptInBuiltIn { model_id } => {
                self.ensure_builtin_llama_probed();
                if !self.coach.has_bundled_llama() {
                    return;
                }
                self.coach.opted_in = true;
                self.coach.opt_in_dialog_open = false;
                self.coach.engine = CoachEngine::BuiltIn;
                self.coach.draft_engine = CoachEngine::BuiltIn;
                self.coach.builtin_model_id = model_id.clone();
                self.coach.draft_builtin_model_id = model_id.clone();
                self.coach.open = true;
                self.settings.ai_opted_in = true;
                self.settings.ai_engine = Some(CoachEngine::BuiltIn);
                self.settings.ai_builtin_model = Some(model_id.clone());
                self.settings.ai_experimental_models = self.coach.experimental_models;
                let _ = self.settings.save();

                self.coach.refresh_downloaded_models();
                let model = resolve_builtin_model(Some(&model_id));
                if is_model_downloaded(&self.coach.models_dir, model) {
                    self.start_coach_sidecar(ctx);
                } else {
                    self.start_coach_model_download(&model_id, ctx);
                }
            }
            CoachAction::ConfirmOptInExternal {
                endpoint,
                model,
                cf_client_id,
                cf_client_secret,
            } => {
                self.stop_coach_sidecar();
                self.coach.opted_in = true;
                self.coach.opt_in_dialog_open = false;
                self.coach.opt_in_error = None;
                self.coach.pending_remote_confirm = None;
                self.coach.engine = CoachEngine::External;
                self.coach.draft_engine = CoachEngine::External;
                self.coach.endpoint = endpoint.clone();
                self.coach.model = model.clone();
                self.coach.draft_endpoint = endpoint.clone();
                self.coach.draft_model = model.clone();
                self.coach.open = true;
                self.apply_external_cf_access(&endpoint, cf_client_id, cf_client_secret);
                self.settings.ai_opted_in = true;
                self.settings.ai_engine = Some(CoachEngine::External);
                self.settings.ai_endpoint = Some(endpoint);
                self.settings.ai_model = Some(model);
                let _ = self.settings.save();
                self.refresh_coach_models(ctx);
            }
            CoachAction::ConfirmOptInCli {
                tool,
                model,
                binary_path,
            } => {
                self.stop_coach_sidecar();
                reset_opencode_session(&self.coach_opencode_session);
                self.coach.opted_in = true;
                self.coach.cli_cloud_opted_in = true;
                self.coach.opt_in_dialog_open = false;
                self.coach.opt_in_error = None;
                self.coach.server_error = None;
                self.coach.engine = CoachEngine::CliAgent;
                self.coach.draft_engine = CoachEngine::CliAgent;
                self.coach.cli_tool = tool;
                self.coach.draft_cli_tool = tool;
                self.coach.cli_model = model.clone();
                self.coach.draft_cli_model = model.clone();
                self.coach.cli_binary_override = binary_path.clone();
                self.coach.draft_cli_binary_override = binary_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                self.coach.cli_probe = None;
                self.coach.open = true;
                self.settings.ai_opted_in = true;
                self.settings.ai_cli_cloud_opted_in = true;
                self.settings.ai_engine = Some(CoachEngine::CliAgent);
                self.settings.ai_cli_tool = Some(tool);
                self.settings.ai_cli_model = (!model.trim().is_empty()).then_some(model);
                self.settings.ai_cli_path = binary_path;
                let _ = self.settings.save();
                self.probe_cli_agent(ctx);
            }
            CoachAction::ConfirmCliCloudOptIn => {
                self.coach.cli_cloud_opted_in = true;
                self.coach.server_error = None;
                self.settings.ai_cli_cloud_opted_in = true;
                let _ = self.settings.save();
                self.probe_cli_agent(ctx);
            }
            CoachAction::RevokeCliCloudOptIn => {
                self.cancel_active_coach_request();
                reset_opencode_session(&self.coach_opencode_session);
                self.coach.cli_cloud_opted_in = false;
                self.settings.ai_cli_cloud_opted_in = false;
                let _ = self.settings.save();
            }
            CoachAction::SaveCliConfig {
                tool,
                model,
                binary_path,
            } => {
                self.cancel_active_coach_request();
                reset_opencode_session(&self.coach_opencode_session);
                self.coach.cli_tool = tool;
                self.coach.draft_cli_tool = tool;
                self.coach.cli_model = model.clone();
                self.coach.draft_cli_model = model.clone();
                self.coach.cli_binary_override = binary_path.clone();
                self.coach.draft_cli_binary_override = binary_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                self.coach.cli_probe = None;
                self.coach.server_error = None;
                self.settings.ai_cli_tool = Some(tool);
                self.settings.ai_cli_model = (!model.trim().is_empty()).then_some(model);
                self.settings.ai_cli_path = binary_path;
                let _ = self.settings.save();
                self.probe_cli_agent(ctx);
            }
            CoachAction::SelectCliTool(tool) => {
                self.cancel_active_coach_request();
                reset_opencode_session(&self.coach_opencode_session);
                self.coach.cli_tool = tool;
                self.coach.draft_cli_tool = tool;
                self.coach.cli_model.clear();
                self.coach.draft_cli_model.clear();
                self.coach.cli_binary_override = None;
                self.coach.draft_cli_binary_override.clear();
                self.coach.cli_probe = None;
                self.coach.server_error = None;
                self.settings.ai_cli_tool = Some(tool);
                self.settings.ai_cli_model = None;
                self.settings.ai_cli_path = None;
                let _ = self.settings.save();
                self.probe_cli_agent(ctx);
            }
            CoachAction::SelectCliModel(model) => {
                reset_opencode_session(&self.coach_opencode_session);
                self.coach.cli_model = model.clone();
                self.coach.draft_cli_model = model.clone();
                self.settings.ai_cli_model = (!model.trim().is_empty()).then_some(model);
                let _ = self.settings.save();
            }
            CoachAction::BrowseCliBinary => {
                if let Some(picked) = rfd::FileDialog::new()
                    .set_title("Select CLI Agent Binary")
                    .pick_file()
                {
                    let display = picked.display().to_string();
                    self.coach.draft_cli_binary_override = display;
                    if !self.coach.opt_in_dialog_open {
                        reset_opencode_session(&self.coach_opencode_session);
                        self.coach.cli_binary_override = Some(picked.clone());
                        self.coach.cli_probe = None;
                        self.coach.server_error = None;
                        self.settings.ai_cli_path = Some(picked);
                        let _ = self.settings.save();
                        self.probe_cli_agent(ctx);
                    }
                }
            }
            CoachAction::ClearCliBinaryPath => {
                reset_opencode_session(&self.coach_opencode_session);
                self.coach.cli_binary_override = None;
                self.coach.draft_cli_binary_override.clear();
                self.coach.cli_probe = None;
                self.settings.ai_cli_path = None;
                let _ = self.settings.save();
                self.probe_cli_agent(ctx);
            }
            CoachAction::RefreshCliProbe => {
                self.coach.server_error = None;
                self.probe_cli_agent(ctx);
            }
            CoachAction::ConfirmRemoteHost {
                host_key,
                endpoint,
                model,
                cf_client_id,
                cf_client_secret,
                from_opt_in,
            } => {
                let normalized_host = host_key.trim().to_ascii_lowercase();
                if !normalized_host.is_empty() {
                    self.coach
                        .trusted_remote_hosts
                        .insert(normalized_host.clone());
                    self.settings.trust_remote_host(&normalized_host);
                }
                self.coach.pending_remote_confirm = None;
                self.coach.opt_in_error = None;
                self.coach.server_error = None;
                self.coach.config_open = false;
                if from_opt_in {
                    self.stop_coach_sidecar();
                    self.coach.opted_in = true;
                    self.coach.opt_in_dialog_open = false;
                    self.coach.engine = CoachEngine::External;
                    self.coach.draft_engine = CoachEngine::External;
                    self.coach.open = true;
                    self.settings.ai_opted_in = true;
                    self.settings.ai_engine = Some(CoachEngine::External);
                }
                if !endpoint.is_empty() {
                    self.coach.endpoint = endpoint.clone();
                    self.coach.draft_endpoint = endpoint.clone();
                    self.settings.ai_endpoint = Some(endpoint.clone());
                }
                if !model.is_empty() {
                    self.coach.model = model.clone();
                    self.coach.draft_model = model.clone();
                    self.settings.ai_model = Some(model);
                }
                self.apply_external_cf_access(
                    &self.coach.endpoint.clone(),
                    cf_client_id,
                    cf_client_secret,
                );
                let _ = self.settings.save();
                self.refresh_coach_models(ctx);
            }
            CoachAction::CancelRemoteHostConfirm => {
                self.coach.pending_remote_confirm = None;
                self.coach.draft_endpoint = self.coach.endpoint.clone();
                self.coach.draft_model = self.coach.model.clone();
                self.coach.draft_cf_access_client_id = self.coach.cf_access_client_id.clone();
                self.coach.draft_cf_access_client_secret =
                    self.coach.cf_access_client_secret.clone();
            }
            CoachAction::SwitchEngine(engine) => {
                if engine == CoachEngine::BuiltIn {
                    self.ensure_builtin_llama_probed();
                }
                if engine == CoachEngine::BuiltIn && !self.coach.has_bundled_llama() {
                    return;
                }
                self.cancel_active_coach_request();
                self.cancel_active_coach_download();
                self.stop_coach_sidecar();
                self.coach.engine = engine;
                self.coach.draft_engine = engine;
                self.coach.pending_download_confirm_model_id = None;
                self.coach.server_error = None;
                self.coach.sidecar_error = None;
                self.coach.download_error = None;
                self.settings.ai_engine = Some(engine);
                let _ = self.settings.save();
                self.activate_coach_engine(ctx);
            }
            CoachAction::SetExperimentalModels(enabled) => {
                self.coach.experimental_models = enabled;
                self.coach.pending_download_confirm_model_id = None;
                self.settings.ai_experimental_models = enabled;
                if !enabled {
                    let current = resolve_builtin_model(Some(&self.coach.builtin_model_id));
                    if current.experimental && !self.coach.is_builtin_downloaded(current.id) {
                        let fallback =
                            default_builtin_model_for_ram(self.coach.detected_system_ram_gb)
                                .id
                                .to_string();
                        self.coach.builtin_model_id = fallback.clone();
                        self.coach.draft_builtin_model_id = fallback.clone();
                        self.settings.ai_builtin_model = Some(fallback);
                    }
                }
                let _ = self.settings.save();
                self.coach
                    .refresh_disk_space_check(&self.coach.builtin_model_id.clone());
            }
            CoachAction::SelectBuiltinModel(model_id) => {
                self.cancel_active_coach_request();
                self.stop_coach_sidecar();
                self.coach.builtin_model_id = model_id.clone();
                self.coach.draft_builtin_model_id = model_id.clone();
                self.coach.download_error = None;
                self.coach.sidecar_error = None;
                self.settings.ai_builtin_model = Some(model_id.clone());
                let _ = self.settings.save();
                self.coach.refresh_downloaded_models();
                self.coach.refresh_disk_space_check(&model_id);
                let model = resolve_builtin_model(Some(&model_id));
                if is_model_downloaded(&self.coach.models_dir, model) {
                    self.start_coach_sidecar(ctx);
                }
            }
            CoachAction::DownloadBuiltinModel(model_id) => {
                if resolve_builtin_model(Some(&model_id)).retired {
                    return;
                }
                self.settings.ai_builtin_model = Some(model_id.clone());
                let _ = self.settings.save();
                self.start_coach_model_download(&model_id, ctx);
            }
            CoachAction::CancelDownload => {
                self.cancel_active_coach_download();
            }
            CoachAction::RemoveBuiltinModel(model_id) => {
                let model = resolve_builtin_model(Some(&model_id));
                if self.coach.sidecar_model_id.as_deref() == Some(model.id)
                    || self.coach.builtin_model_id == model.id
                {
                    self.cancel_active_coach_request();
                    self.stop_coach_sidecar();
                }
                let _ = remove_downloaded_model(&self.coach.models_dir, model);
                self.coach.refresh_downloaded_models();
                if model.retired {
                    let fallback = default_builtin_model_for_ram(self.coach.detected_system_ram_gb)
                        .id
                        .to_string();
                    if self.coach.builtin_model_id == model.id {
                        self.coach.builtin_model_id = fallback.clone();
                        self.settings.ai_builtin_model = Some(fallback.clone());
                        let _ = self.settings.save();
                    }
                    if self.coach.draft_builtin_model_id == model.id {
                        self.coach.draft_builtin_model_id = fallback;
                    }
                }
                self.coach
                    .refresh_disk_space_check(&self.coach.builtin_model_id.clone());
            }
            CoachAction::RetryBuiltInSidecar => {
                self.start_coach_sidecar(ctx);
            }
            CoachAction::SaveExternalConfig {
                endpoint,
                model,
                cf_client_id,
                cf_client_secret,
            } => {
                self.coach.pending_remote_confirm = None;
                if !endpoint.is_empty() {
                    self.coach.endpoint = endpoint.clone();
                    self.coach.draft_endpoint = endpoint.clone();
                    self.settings.ai_endpoint = Some(endpoint.clone());
                }
                if !model.is_empty() {
                    self.coach.model = model.clone();
                    self.coach.draft_model = model.clone();
                    self.settings.ai_model = Some(model);
                }
                self.apply_external_cf_access(
                    &self.coach.endpoint.clone(),
                    cf_client_id,
                    cf_client_secret,
                );
                let _ = self.settings.save();
                self.refresh_coach_models(ctx);
            }
            CoachAction::SelectExternalModel(model) => {
                self.coach.model = model.clone();
                self.coach.draft_model = model.clone();
                self.settings.ai_model = Some(model);
                let _ = self.settings.save();
            }
            CoachAction::RefreshExternalModels => {
                self.refresh_coach_models(ctx);
            }
            CoachAction::SwitchMode(mode) => {
                self.coach.mode = mode;
            }
            CoachAction::ClearHistory => {
                self.cancel_active_coach_request();
                reset_opencode_session(&self.coach_opencode_session);
                self.coach.server_error = None;
                self.coach.clear_current_history();
            }
            CoachAction::SubmitQuestion(question) => {
                if question.trim().is_empty() {
                    let diag = self
                        .diagnostics
                        .get(self.output_state.selected_idx)
                        .or_else(|| self.diagnostics.first())
                        .cloned();
                    self.submit_coach_request(self.coach.mode, question, diag, ctx);
                } else if self.coach.uses_agent_edit(self.coach.mode) {
                    // With [AGENT] on and CODE selected, a typed request is an agent edit.
                    self.submit_coach_request(CoachMode::Code, question, None, ctx);
                } else {
                    self.submit_coach_request(CoachMode::Ask, question, None, ctx);
                }
            }
            CoachAction::RetryTurn(turn_id) => {
                if let Some(turn) = self.coach.current_turns().iter().find(|t| t.id == turn_id) {
                    let mode = turn.mode;
                    let question = turn.retry_question.clone();
                    let diag = turn.retry_diagnostic.clone();
                    self.submit_coach_request(mode, question, diag, ctx);
                }
            }
            CoachAction::CancelRequest => {
                self.cancel_active_coach_request();
            }
            CoachAction::ApplyVerifiedCode(new_code) => {
                self.apply_coach_code(new_code, ctx);
            }
            CoachAction::SetCliAgentMode(enabled) => {
                self.coach.cli_agent_mode = enabled;
                self.settings.ai_cli_agent_mode = enabled;
                let _ = self.settings.save();
            }
            CoachAction::ApplyAgentEdit(turn_id) => {
                let staged_code = self
                    .coach
                    .current_turns()
                    .iter()
                    .find(|t| t.id == turn_id)
                    .and_then(agent_edit_applicable_code);
                let base_matches = self
                    .coach
                    .current_turns()
                    .iter()
                    .find(|t| t.id == turn_id)
                    .and_then(|t| t.agent.as_ref())
                    .is_some_and(|a| a.base_source == self.code);
                if let Some(code) = staged_code.filter(|_| !self.is_read_only()) {
                    let resolution = if base_matches {
                        self.apply_coach_code(code, ctx);
                        AgentEditResolution::Applied
                    } else {
                        AgentEditResolution::Stale
                    };
                    if let Some(agent) = self
                        .coach
                        .current_turn_mut(turn_id)
                        .and_then(|t| t.agent.as_mut())
                    {
                        agent.resolution = Some(resolution);
                    }
                }
            }
            CoachAction::RejectAgentEdit(turn_id) => {
                if let Some(agent) = self
                    .coach
                    .current_turn_mut(turn_id)
                    .and_then(|t| t.agent.as_mut())
                {
                    if agent.resolution.is_none() {
                        agent.resolution = Some(AgentEditResolution::Rejected);
                    }
                }
            }
            CoachAction::CloseCoach => {
                self.close_coach();
            }
        }
    }

    fn update_checks_disabled(&self) -> bool {
        self.no_update_check || self.settings.update_check_disabled
    }

    fn effective_last_update_check(&self) -> Option<u64> {
        match (
            self.settings.update_last_check,
            self.last_update_check_attempt,
        ) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    }

    fn maybe_trigger_update_check(&mut self, trigger: UpdateCheckTrigger, ctx: &egui::Context) {
        let now = unix_now_secs();
        let last_check = self.effective_last_update_check();
        if !should_start_update_check(
            trigger,
            self.update_checks_disabled(),
            now,
            last_check,
            self.last_focus_update_check,
            self.update_check_in_flight,
        ) {
            return;
        }

        let ctx_clone = ctx.clone();
        match spawn_update_check(
            self.update_config.clone(),
            self.settings.clone(),
            self.update_tx.clone(),
            move || {
                ctx_clone.request_repaint();
            },
        ) {
            Ok(()) => {
                self.update_check_in_flight = true;
                self.last_update_check_attempt = Some(now);
                if trigger == UpdateCheckTrigger::FocusRegained {
                    self.last_focus_update_check = Some(now);
                }
            }
            Err(err) => {
                if self.update_ui.apply_check_result(Err(err)) {
                    self.help_open = false;
                }
            }
        }
    }

    fn trigger_manual_update_check(&mut self, ctx: &egui::Context) {
        if self.update_ui.is_installing() {
            self.help_open = false;
            self.update_ui.dialog_open = true;
            return;
        }
        self.update_ui.begin_manual_check();
        self.maybe_trigger_update_check(UpdateCheckTrigger::Manual, ctx);
    }

    fn check_update_triggers(
        &mut self,
        ctx: &egui::Context,
        window_focused: bool,
        window_visible: bool,
    ) {
        let regained = window_regained_attention(
            self.prev_window_focused,
            self.prev_window_visible,
            window_focused,
            window_visible,
        );
        self.prev_window_focused = Some(window_focused);
        self.prev_window_visible = Some(window_visible);

        if regained {
            self.maybe_trigger_update_check(UpdateCheckTrigger::FocusRegained, ctx);
        }

        if !self.update_checks_disabled() && !self.update_check_in_flight {
            self.maybe_trigger_update_check(UpdateCheckTrigger::Periodic, ctx);
            if !self.update_check_in_flight {
                if let Some(last) = self.effective_last_update_check() {
                    let now = unix_now_secs();
                    let elapsed = now.saturating_sub(last);
                    let remaining = UPDATE_CHECK_INTERVAL_SECS.saturating_sub(elapsed).max(1);
                    ctx.request_repaint_after(Duration::from_secs(remaining));
                }
            }
        }
    }

    fn poll_update_events(&mut self, ctx: &egui::Context) {
        while let Ok(ev) = self.update_rx.try_recv() {
            match ev {
                UpdateEvent::CheckFinished { result, checked_at } => {
                    self.update_check_in_flight = false;
                    if let Some(ts) = checked_at {
                        self.settings.update_last_check = Some(ts);
                        let _ = self.settings.save();
                    }
                    let mapped = result.map(|opt| opt.map(|boxed| *boxed));
                    if self.update_ui.apply_check_result(mapped) {
                        self.help_open = false;
                    }
                }
                UpdateEvent::StageChanged(stage) => {
                    self.update_ui.install_stage = Some(stage);
                    self.update_ui.error = None;
                }
                UpdateEvent::DownloadProgress {
                    downloaded_bytes,
                    total_bytes,
                } => {
                    self.update_ui.downloaded_bytes = downloaded_bytes;
                    self.update_ui.total_bytes = total_bytes;
                }
                UpdateEvent::InstallCancelled => {
                    self.update_ui.install_stage = None;
                    self.update_ui.cancel_flag = None;
                    self.update_ui.downloaded_bytes = 0;
                    self.update_ui.total_bytes = 0;
                    self.update_ui.error = None;
                }
                UpdateEvent::InstallReadyToExit { message } => {
                    eprintln!("hipparchia-editor updater: {message}; exiting for restart");
                    self.close_coach();
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                UpdateEvent::InstallFailed(err) => {
                    self.update_ui.install_stage = None;
                    self.update_ui.cancel_flag = None;
                    self.update_ui.error = Some(err);
                    self.update_ui.show_error_details = false;
                }
            }
        }
    }

    fn handle_update_action(&mut self, action: UpdateAction, ctx: &egui::Context) {
        match action {
            UpdateAction::InstallAndRestart => {
                if self.update_ui.is_installing() {
                    return;
                }
                let Some(update) = self.update_ui.available.clone() else {
                    return;
                };
                // Stop bundled llama-server so files in llama/ are not locked during install.
                self.close_coach();
                let cancel = Arc::new(AtomicBool::new(false));
                self.update_ui.cancel_flag = Some(Arc::clone(&cancel));
                self.update_ui.install_stage = Some(crate::updater::InstallStage::Downloading);
                self.update_ui.downloaded_bytes = 0;
                self.update_ui.total_bytes = update.asset.size;
                self.update_ui.error = None;
                self.update_ui.show_error_details = false;

                let ctx_clone = ctx.clone();
                spawn_install_update(
                    self.update_config.clone(),
                    update,
                    cancel,
                    self.update_tx.clone(),
                    move || {
                        ctx_clone.request_repaint();
                    },
                );
            }
            UpdateAction::CancelInstall => {
                self.cancel_active_update_download();
            }
            UpdateAction::Later => {
                self.update_ui.mark_later();
            }
            UpdateAction::SkipVersion(version) => {
                self.settings.update_skipped_version = Some(version);
                let _ = self.settings.save();
                self.update_ui.mark_skipped();
            }
            UpdateAction::OpenReleasePage(url) => {
                if let Err(err) = open_url_in_browser(&url) {
                    self.update_ui.error = Some(err);
                }
            }
        }
    }

    fn cancel_active_update_download(&mut self) {
        if let Some(flag) = self.update_ui.cancel_flag.take() {
            flag.store(true, Ordering::Relaxed);
        }
    }

    fn poll_watch_events(&mut self, ctx: &egui::Context) {
        while let Ok(ev) = self.watch_rx.try_recv() {
            if self.active_user_path() != Some(ev.path.as_path()) {
                continue;
            }
            let normalized = ev.contents.replace("\r\n", "\n");
            if normalized == self.last_disk_contents {
                continue;
            }

            if !self.dirty {
                replace_code_with_undo(ctx, &mut self.code, normalized.clone());
                self.last_disk_contents = normalized;
                self.pending_external_contents = None;
                self.wgsl_checker.check_now(&self.code);
                self.refresh_merged_diagnostics();
                self.trigger_current_build();
            } else {
                self.pending_external_contents = Some(normalized);
                self.trigger_current_build();
            }
        }
    }

    fn poll_build_events(&mut self, ctx: &egui::Context) {
        while let Ok(ev) = self.build_rx.try_recv() {
            match ev {
                BuildEvent::Started {
                    request_id,
                    generation,
                    ..
                } => {
                    if generation != self.sketch_generation
                        || request_id < self.latest_requested_build_id
                    {
                        continue;
                    }
                    self.build_state = BuildUiState::Building;
                }
                BuildEvent::Succeeded {
                    request_id,
                    generation,
                    assets_dir,
                    wasm_bytes,
                    output,
                    diagnostics,
                    duration,
                    ..
                } => {
                    if generation != self.sketch_generation
                        || request_id < self.latest_requested_build_id
                        || request_id < self.latest_applied_build_id
                    {
                        continue;
                    }
                    self.latest_applied_build_id = request_id;
                    self.compiler_output = output;
                    self.compiler_diagnostics = diagnostics;
                    self.refresh_merged_diagnostics();
                    self.highlighted_line = None;
                    self.build_state = BuildUiState::Ready { duration };

                    let initial_mouse = self.remembered_mouse(ctx);
                    match ActiveSketch::from_wasm(wasm_bytes, assets_dir, initial_mouse) {
                        Ok(mut sketch) => {
                            sketch.sync_texture(ctx);
                            self.drain_sketch_logs(&mut sketch.runner);
                            let finished_on_first = sketch.runner.should_exit();
                            if sketch.runner.gif_config().is_none() {
                                self.export_frames = sketch
                                    .runner
                                    .duration()
                                    .unwrap_or(DEFAULT_EXPORT_FRAMES)
                                    .max(1);
                            }
                            self.active_sketch = Some(sketch);
                            self.runtime_error = None;
                            if self.paused_at_duration {
                                self.playing = true;
                                self.paused_at_duration = false;
                            }
                            if finished_on_first && !self.loop_playback {
                                self.playing = false;
                                self.paused_at_duration = true;
                            }
                            self.accumulator = Duration::ZERO;
                            self.last_step_tick = Some(Instant::now());
                            self.frame_timestamps.clear();
                            if let Some(auto_path) = self.pending_auto_export_gif.take() {
                                self.start_gif_export_to_path(auto_path, ctx);
                            }
                        }
                        Err(err) => {
                            self.runtime_error = Some(err.to_string());
                            self.output_state.open = true;
                            self.output_state.tab = OutputTab::RawOutput;
                        }
                    }
                }
                BuildEvent::Failed {
                    request_id,
                    generation,
                    summary,
                    output,
                    diagnostics,
                    duration,
                    ..
                } => {
                    if generation != self.sketch_generation
                        || request_id < self.latest_requested_build_id
                        || request_id < self.latest_applied_build_id
                    {
                        continue;
                    }
                    self.latest_applied_build_id = request_id;
                    self.compiler_output = output;
                    self.compiler_diagnostics = diagnostics;
                    self.refresh_merged_diagnostics();
                    self.output_state.selected_idx = 0;
                    self.build_state = BuildUiState::Failed { summary, duration };
                    self.output_state.open = true;
                    self.output_state.tab = if self.diagnostics.is_empty() {
                        OutputTab::RawOutput
                    } else {
                        OutputTab::Problems
                    };
                    // Intentionally keep `self.active_sketch` running uninterrupted
                    // when a save fails on the current sketch (fresh loads already cleared it).
                }
            }
        }
    }

    fn drain_sketch_logs(&mut self, runner: &mut SketchRunner) {
        for line in runner.take_logs() {
            if self.sketch_logs.len() >= MAX_CONSOLE_LOGS {
                self.sketch_logs.pop_front();
            }
            self.sketch_logs.push_back(line);
        }
    }

    fn remembered_mouse(&self, ctx: &egui::Context) -> Option<(f32, f32, bool)> {
        let (mx, my) = self.last_mouse_pos?;
        let pressed = self.canvas_pointer_down && ctx.input(|i| i.pointer.primary_down());
        Some((mx, my, pressed))
    }

    /// Drives the live preview strictly at the sketch's own FPS, and never
    /// schedules repaints when paused, unfocused, minimized, or idle.
    fn tick_playback(&mut self, ctx: &egui::Context, window_active: bool) {
        if !self.playing || !window_active || self.runtime_error.is_some() {
            self.last_step_tick = None;
            return;
        }

        let initial_mouse = self.remembered_mouse(ctx);
        let Some(sketch) = self.active_sketch.as_mut() else {
            return;
        };

        let target_fps = sketch.runner.target_fps().max(1);
        let frame_interval = Duration::from_secs_f64(1.0 / f64::from(target_fps));
        let now = Instant::now();

        let dt = match self.last_step_tick {
            Some(prev) => now.saturating_duration_since(prev).min(frame_interval * 4),
            None => frame_interval,
        };
        self.last_step_tick = Some(now);
        self.accumulator += dt;

        let mut new_logs: Vec<String> = Vec::new();
        if self.accumulator >= frame_interval {
            self.accumulator = self.accumulator.saturating_sub(frame_interval);
            if self.accumulator > frame_interval {
                self.accumulator = Duration::ZERO;
            }

            if sketch.runner.should_exit() {
                if self.loop_playback {
                    if let Err(err) = sketch.restart(initial_mouse) {
                        self.runtime_error = Some(err.to_string());
                        self.playing = false;
                        self.output_state.open = true;
                    } else {
                        sketch.sync_texture(ctx);
                        new_logs = sketch.runner.take_logs();
                        self.record_frame_timestamp(now);
                    }
                } else {
                    self.playing = false;
                    self.paused_at_duration = true;
                }
            } else if let Err(err) = sketch.runner.step() {
                self.runtime_error = Some(err.to_string());
                self.playing = false;
                self.output_state.open = true;
            } else {
                sketch.sync_texture(ctx);
                new_logs = sketch.runner.take_logs();
                let finished = sketch.runner.should_exit();
                self.record_frame_timestamp(now);
                if finished && !self.loop_playback {
                    self.playing = false;
                    self.paused_at_duration = true;
                }
            }
        }

        for line in new_logs {
            if self.sketch_logs.len() >= MAX_CONSOLE_LOGS {
                self.sketch_logs.pop_front();
            }
            self.sketch_logs.push_back(line);
        }

        if self.playing && window_active {
            let remaining = frame_interval.saturating_sub(self.accumulator);
            ctx.request_repaint_after(remaining.max(Duration::from_millis(1)));
        }
    }

    fn step_once(&mut self, ctx: &egui::Context) {
        let initial_mouse = self.remembered_mouse(ctx);
        let Some(sketch) = self.active_sketch.as_mut() else {
            return;
        };
        let step_result = if sketch.runner.should_exit() && self.loop_playback {
            sketch.restart(initial_mouse)
        } else {
            sketch.runner.step()
        };
        match step_result {
            Ok(()) => {
                sketch.sync_texture(ctx);
                let logs = sketch.runner.take_logs();
                for line in logs {
                    if self.sketch_logs.len() >= MAX_CONSOLE_LOGS {
                        self.sketch_logs.pop_front();
                    }
                    self.sketch_logs.push_back(line);
                }
                self.runtime_error = None;
                self.record_frame_timestamp(Instant::now());
            }
            Err(err) => {
                self.runtime_error = Some(err.to_string());
                self.playing = false;
                self.output_state.open = true;
            }
        }
    }

    fn restart_sketch(&mut self, ctx: &egui::Context) {
        let initial_mouse = self.remembered_mouse(ctx);
        let Some(sketch) = self.active_sketch.as_mut() else {
            return;
        };
        match sketch.restart(initial_mouse) {
            Ok(()) => {
                sketch.sync_texture(ctx);
                let logs = sketch.runner.take_logs();
                self.sketch_logs.clear();
                for line in logs {
                    self.sketch_logs.push_back(line);
                }
                self.runtime_error = None;
                let finished_on_first = sketch.runner.should_exit();
                self.paused_at_duration = finished_on_first && !self.loop_playback;
                if self.paused_at_duration {
                    self.playing = false;
                }
                self.accumulator = Duration::ZERO;
                self.last_step_tick = Some(Instant::now());
                self.frame_timestamps.clear();
            }
            Err(err) => {
                self.runtime_error = Some(err.to_string());
                self.playing = false;
                self.output_state.open = true;
            }
        }
    }

    fn record_frame_timestamp(&mut self, now: Instant) {
        self.frame_timestamps.push_back(now);
        let cutoff = now.checked_sub(Duration::from_secs(1)).unwrap_or(now);
        while self.frame_timestamps.front().is_some_and(|&ts| ts < cutoff) {
            self.frame_timestamps.pop_front();
        }
    }

    fn measured_fps(&self) -> f32 {
        let len = self.frame_timestamps.len();
        if len < 2 {
            return 0.0;
        }
        let oldest = self.frame_timestamps.front().unwrap();
        let newest = self.frame_timestamps.back().unwrap();
        let span = newest.saturating_duration_since(*oldest).as_secs_f32();
        if span <= f32::EPSILON {
            0.0
        } else {
            (len - 1) as f32 / span
        }
    }

    fn handle_global_shortcuts(&mut self, ctx: &egui::Context) {
        let popup_active = self.autocomplete.is_open() || self.autocomplete.doc_popup.is_some();
        if !popup_active
            && (self.help_open
                || self.gif_preview_open
                || self.coach.opt_in_dialog_open
                || self.update_ui.dialog_open)
            && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape))
        {
            if self.update_ui.dialog_open {
                if self.update_ui.can_close_dialog() {
                    self.update_ui.close_dialog();
                }
            } else if self.coach.opt_in_dialog_open {
                self.coach.opt_in_dialog_open = false;
            } else if self.help_open {
                self.help_open = false;
            } else {
                self.gif_preview_open = false;
            }
            return;
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::F1))
            || ctx.input_mut(|i| i.consume_shortcut(&HELP_SHORTCUT))
        {
            self.help_open = !self.help_open;
        }
        if ctx.input_mut(|i| i.consume_shortcut(&SAVE_AS_SHORTCUT)) {
            self.save_as_current_file(ctx);
        } else if ctx.input_mut(|i| i.consume_shortcut(&SAVE_SHORTCUT)) {
            self.save_current_file(ctx);
        }
        if ctx.input_mut(|i| i.consume_shortcut(&OPEN_SHORTCUT)) {
            self.open_file_dialog(ctx);
        }
        if ctx.input_mut(|i| i.consume_shortcut(&NEW_SHORTCUT)) {
            self.new_sketch_action(ctx);
        }
        if ctx.input_mut(|i| i.consume_shortcut(&EXPLORER_SHORTCUT)) {
            self.sidebar_open = !self.sidebar_open;
        }
        if ctx.input_mut(|i| i.consume_shortcut(&OUTPUT_SHORTCUT)) {
            self.output_state.open = !self.output_state.open;
        }
        if self.coach_allowed && ctx.input_mut(|i| i.consume_shortcut(&COACH_SHORTCUT)) {
            self.toggle_coach(ctx);
        }
        if ctx.input_mut(|i| i.consume_shortcut(&EXPORT_SHORTCUT)) {
            self.trigger_gif_export(ctx);
        }
        if ctx.input_mut(|i| i.consume_shortcut(&PLAY_SHORTCUT))
            || ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::F5))
        {
            self.toggle_play(ctx);
        }
        if ctx.input_mut(|i| i.consume_shortcut(&RESTART_SHORTCUT)) {
            self.restart_sketch(ctx);
        }
        if !self.playing && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::F6)) {
            self.step_once(ctx);
        }
        if ctx.input_mut(|i| i.consume_shortcut(&LOOP_SHORTCUT)) {
            self.toggle_loop();
        }
        if self.active_example().is_some() && ctx.input_mut(|i| i.consume_shortcut(&DUP_SHORTCUT)) {
            if let Some(ex) = self.active_example() {
                self.duplicate_example_to_my_sketches(ex, ctx);
            }
        }
        if ctx.input_mut(|i| i.consume_shortcut(&THEME_SHORTCUT)) {
            self.invert_theme(ctx);
        }
        if ctx.input_mut(|i| i.consume_shortcut(&SYNTAX_SHORTCUT)) {
            self.syntax_enabled = !self.syntax_enabled;
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::SHIFT, Key::F8)) {
            self.jump_diagnostic(false);
        } else if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::F8)) {
            self.jump_diagnostic(true);
        }
        if ctx.input_mut(|i| i.consume_shortcut(&FOCUS_1_SHORTCUT)) {
            self.sidebar_open = true;
            self.focused_pane = FocusedPane::Explorer;
        }
        if ctx.input_mut(|i| i.consume_shortcut(&FOCUS_2_SHORTCUT)) {
            self.focused_pane = FocusedPane::Code;
            self.request_code_focus = true;
        }
        if ctx.input_mut(|i| i.consume_shortcut(&FOCUS_3_SHORTCUT)) {
            self.focused_pane = FocusedPane::Render;
        }
        if ctx.input_mut(|i| i.consume_shortcut(&FOCUS_4_SHORTCUT)) {
            self.output_state.open = true;
            self.focused_pane = FocusedPane::Output;
        }
    }

    fn render_top_bar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let p = self.palette;

        let bar_frame = egui::Frame::NONE
            .fill(p.bg)
            .inner_margin(Margin::symmetric(6, 3));

        egui::Panel::top("top_toolbar")
            .frame(bar_frame)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .add(egui::Button::new("[OPEN]").frame(false))
                        .on_hover_text("Open sketch (Ctrl/Cmd+O)")
                        .clicked()
                    {
                        self.open_file_dialog(&ctx);
                    }
                    if ui
                        .add(egui::Button::new("[NEW]").frame(false))
                        .on_hover_text("New sketch (Ctrl/Cmd+N)")
                        .clicked()
                    {
                        self.new_sketch_action(&ctx);
                    }
                    let save_lbl = if self.dirty { "[SAVE*]" } else { "[SAVE]" };
                    if ui
                        .add_enabled(
                            !self.is_read_only(),
                            egui::Button::new(save_lbl).frame(false),
                        )
                        .on_hover_text("Save & compile sketch (Ctrl/Cmd+S)")
                        .clicked()
                    {
                        self.save_current_file(&ctx);
                    }
                    if ui
                        .add(egui::Button::new("[SAVE AS]").frame(false))
                        .on_hover_text("Save sketch as... (Ctrl/Cmd+Shift+S)")
                        .clicked()
                    {
                        self.save_as_current_file(&ctx);
                    }
                    if let Some(ex) = self.active_example() {
                        if ui.add(egui::Button::new("[DUP]").frame(false)).clicked() {
                            self.duplicate_example_to_my_sketches(ex, &ctx);
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let help_lbl = if self.help_open {
                            "[HELP*]"
                        } else {
                            "[HELP:F1]"
                        };
                        if ui.add(egui::Button::new(help_lbl).frame(false)).clicked() {
                            self.help_open = !self.help_open;
                        }
                        let theme_lbl = if self.dark_mode {
                            "[THEME:DARK]"
                        } else {
                            "[THEME:LIGHT]"
                        };
                        if ui.add(egui::Button::new(theme_lbl).frame(false)).clicked() {
                            self.invert_theme(&ctx);
                        }
                        let out_lbl = if self.output_state.open {
                            "[OUTPUT*]"
                        } else {
                            "[OUTPUT]"
                        };
                        if ui.add(egui::Button::new(out_lbl).frame(false)).clicked() {
                            self.output_state.open = !self.output_state.open;
                        }
                        if self.coach_allowed {
                            let ai_lbl = if self.coach.open {
                                "[AI:ON]"
                            } else {
                                "[AI:OFF]"
                            };
                            if ui
                                .add(egui::Button::new(ai_lbl).frame(false))
                                .on_hover_text("Toggle local AI Coach (Ctrl/Cmd+K)")
                                .clicked()
                            {
                                self.toggle_coach(&ctx);
                            }
                        }
                        if let Some(chip_lbl) = self.update_ui.top_bar_chip_label() {
                            if ui
                                .add(
                                    egui::Button::new(RichText::new(chip_lbl).color(p.fg))
                                        .frame(false),
                                )
                                .on_hover_text("Review and install Hipparchia Editor update")
                                .clicked()
                            {
                                self.update_ui.open_available_dialog();
                            }
                        }
                    });
                });
                let r = ui.max_rect();
                ui.painter().line_segment(
                    [
                        egui::pos2(r.left() - 6.0, r.bottom() + 3.0),
                        egui::pos2(r.right() + 6.0, r.bottom() + 3.0),
                    ],
                    p.rule(),
                );
            });

        if let Some(help) = self.toolchain_status.help_message() {
            egui::Panel::top("toolchain_banner")
                .frame(
                    egui::Frame::NONE
                        .fill(p.surface)
                        .inner_margin(Margin::symmetric(8, 4)),
                )
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "[TOOLCHAIN] {}",
                                self.toolchain_status.summary()
                            ))
                            .color(p.fg),
                        );
                        if ui.button("[RECHECK]").clicked() {
                            self.recheck_toolchain(&ctx);
                        }
                    });
                    ui.label(RichText::new(help).color(p.muted).small());
                    thin_hrule(ui, p);
                });
        }

        if let Some(err) = self.io_error.clone() {
            egui::Panel::top("io_error_banner")
                .frame(
                    egui::Frame::NONE
                        .fill(p.surface)
                        .inner_margin(Margin::symmetric(8, 3)),
                )
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("[IO] {err}")).color(p.fg));
                        if ui.button("[DISMISS]").clicked() {
                            self.io_error = None;
                        }
                    });
                    thin_hrule(ui, p);
                });
        }
    }

    fn render_status_line(&mut self, ui: &mut egui::Ui, window_active: bool) {
        let p = self.palette;
        let frame = egui::Frame::NONE
            .fill(p.fg)
            .inner_margin(Margin::symmetric(8, 2));

        let mut reveal_path: Option<PathBuf> = None;

        egui::Panel::bottom("vim_status_line")
            .frame(frame)
            .show(ui, |ui| {
                ui.visuals_mut().override_text_color = Some(p.bg);
                ui.horizontal(|ui| {
                    let build_text = if self.toolchain_status.toolchain().is_none() {
                        "NO TOOLCHAIN".to_string()
                    } else if self.runtime_error.is_some() {
                        "RUNTIME ERR".to_string()
                    } else if self.gif_exporting {
                        "EXPORTING GIF...".to_string()
                    } else {
                        match &self.build_state {
                            BuildUiState::Idle => "IDLE".to_string(),
                            BuildUiState::Building => "BUILDING...".to_string(),
                            BuildUiState::Ready { duration } => {
                                format!("READY {:.2}s", duration.as_secs_f32())
                            }
                            BuildUiState::Failed { duration, .. } => {
                                if self.active_sketch.is_some() {
                                    format!("ERR {:.2}s (PREV RUNNING)", duration.as_secs_f32())
                                } else {
                                    format!("ERR {:.2}s", duration.as_secs_f32())
                                }
                            }
                        }
                    };

                    let playback_text = if let Some(sketch) = &self.active_sketch {
                        let fc = sketch.runner.frame_count();
                        let tfps = sketch.runner.target_fps();
                        let frame_part = match sketch.runner.duration() {
                            Some(dur) => format!("F:{fc}/{dur}"),
                            None => format!("F:{fc}"),
                        };
                        let state_tag = if !self.playing {
                            "PAUSED"
                        } else if !window_active {
                            "IDLE"
                        } else {
                            "PLAY"
                        };
                        let fps_part = if self.playing && window_active {
                            format!("{:.1}/{tfps}fps", self.measured_fps())
                        } else {
                            format!("0.0/{tfps}fps")
                        };
                        format!(
                            "{state_tag} {frame_part} {fps_part} {}x{}@{:.1}x",
                            sketch.canvas_width,
                            sketch.canvas_height,
                            sketch.runner.zoom()
                        )
                    } else {
                        "NO SKETCH".to_string()
                    };

                    let loop_text = if self.loop_playback {
                        "LOOP:ON"
                    } else {
                        "LOOP:OFF"
                    };

                    let (ln, col) = self.cursor_line_col;
                    let right =
                        format!("{playback_text} | {loop_text} | Ln {ln}, Col {col} | F1:HELP");

                    let has_user_file = self.active_user_path().is_some();
                    let font_id = egui::TextStyle::Body.resolve(ui.style());
                    let (char_w, right_w, fixed_left_w) = ui.fonts_mut(|fonts| {
                        let cw = fonts.glyph_width(&font_id, 'M').max(6.0);
                        let rw = fonts
                            .layout_no_wrap(right.clone(), font_id.clone(), p.bg)
                            .size()
                            .x;
                        let dirty_str = if self.dirty && has_user_file {
                            " [+]"
                        } else {
                            ""
                        };
                        let show_str = if has_user_file { " [SHOW]" } else { "" };
                        let fixed = format!("HIPPARCHIA | {dirty_str}{show_str} | {build_text}");
                        let flw = fonts.layout_no_wrap(fixed, font_id.clone(), p.bg).size().x;
                        (cw, rw, flw)
                    });

                    ui.spacing_mut().item_spacing.x = 4.0;
                    let budget_px =
                        (ui.available_width() - right_w - fixed_left_w - 40.0).max(char_w * 12.0);
                    let max_path_chars = ((budget_px / char_w).floor() as usize).max(12);

                    ui.label(RichText::new("HIPPARCHIA |").color(p.bg));

                    match &self.document {
                        Some(DocumentSource::UserFile(path)) => {
                            let full_display = path.display().to_string();
                            let short = shorten_path_for_display(path);
                            let shown = truncate_path_left(&short, max_path_chars);
                            let path_text = if self.dirty {
                                format!("{shown} [+]")
                            } else {
                                shown
                            };
                            ui.label(RichText::new(path_text).color(p.bg))
                                .on_hover_text(full_display);
                            if ui
                                .add(
                                    egui::Button::new(RichText::new("[SHOW]").color(p.bg))
                                        .frame(false),
                                )
                                .on_hover_text(reveal_button_tooltip())
                                .clicked()
                            {
                                reveal_path = Some(path.clone());
                            }
                        }
                        Some(DocumentSource::ReadOnlyExample(ex)) => {
                            ui.label(RichText::new(format!("{}.rs [RO]", ex.id)).color(p.bg));
                        }
                        None => {
                            ui.label(RichText::new("untitled.rs").color(p.bg));
                        }
                    }

                    ui.label(RichText::new(format!("| {build_text}")).color(p.bg));

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(RichText::new(right).color(p.bg));
                    });
                });
            });

        if let Some(path) = reveal_path {
            if let Err(err) = reveal_in_file_manager(&path) {
                self.io_error = Some(err);
                self.output_state.open = true;
            }
        }
    }

    fn render_sidebar(&mut self, ui: &mut egui::Ui) {
        if !self.sidebar_open {
            return;
        }
        let ctx = ui.ctx().clone();
        let active = match &self.document {
            Some(DocumentSource::UserFile(p)) => ActiveSidebarItem::UserFile(p.as_path()),
            Some(DocumentSource::ReadOnlyExample(ex)) => ActiveSidebarItem::Example(ex.id),
            None => ActiveSidebarItem::None,
        };
        let my_dir = self.settings.my_sketches_dir.as_deref();
        let focused = self.focused_pane == FocusedPane::Explorer;
        let action = show_explorer(
            ui,
            &mut self.explorer_state,
            my_dir,
            &self.user_sketches,
            active,
            focused,
            self.palette,
        );

        if let Some(action) = action {
            match action {
                SidebarAction::FocusExplorer => {
                    self.focused_pane = FocusedPane::Explorer;
                }
                SidebarAction::PickMySketchesFolder => {
                    self.pick_my_sketches_folder();
                }
                SidebarAction::RefreshMySketches => {
                    self.refresh_user_sketches();
                }
                SidebarAction::OpenUserSketch(path) => {
                    self.open_file(path, &ctx);
                }
                SidebarAction::CreateFromTemplate(tpl) => {
                    self.create_from_template(tpl, &ctx);
                }
                SidebarAction::OpenExample(ex) => {
                    self.open_example(ex);
                }
                SidebarAction::DuplicateExample(ex) => {
                    self.duplicate_example_to_my_sketches(ex, &ctx);
                }
            }
        }
    }

    fn render_bottom_panel(&mut self, ui: &mut egui::Ui) {
        let build_status_text = match &self.build_state {
            BuildUiState::Building => "Compiling sketch to wasm32-unknown-unknown...",
            BuildUiState::Ready { .. } => "No errors or warnings.",
            BuildUiState::Failed { summary, .. } => summary.as_str(),
            BuildUiState::Idle => "Save the sketch (Ctrl/Cmd+S) to compile.",
        };
        let toolchain_summary = self.toolchain_status.summary();
        let focused = self.focused_pane == FocusedPane::Output;
        let missing_main_fix = if !self.is_read_only() && has_missing_main_error(&self.diagnostics)
        {
            detect_missing_sketch_macro(&self.code)
        } else {
            None
        };

        let show_explain_button = self.coach_allowed && self.coach.open;
        let action = show_output_pane(
            ui,
            &mut self.output_state,
            &self.diagnostics,
            missing_main_fix.as_deref(),
            &self.compiler_output,
            self.io_error.as_deref(),
            self.runtime_error.as_deref(),
            self.gif_export_error.as_deref(),
            &self.sketch_logs,
            &toolchain_summary,
            build_status_text,
            show_explain_button,
            focused,
            self.palette,
        );

        if let Some(action) = action {
            match action {
                OutputAction::FocusOutput => {
                    self.focused_pane = FocusedPane::Output;
                }
                OutputAction::JumpTo(line, col) => {
                    self.pending_jump = Some((line, col));
                    self.highlighted_line = Some(line);
                    self.focused_pane = FocusedPane::Code;
                }
                OutputAction::AppendSketchMacro(snippet) => {
                    if !self.is_read_only() {
                        self.code = append_sketch_macro(&self.code, &snippet);
                        self.dirty = self.code != self.last_disk_contents;
                        let last_line = self.code.lines().count().max(1);
                        self.pending_jump = Some((last_line, 1));
                        self.highlighted_line = Some(last_line);
                        self.focused_pane = FocusedPane::Code;
                        if self.active_user_path().is_some() {
                            let ctx = ui.ctx().clone();
                            self.save_current_file(&ctx);
                        }
                    }
                }
                OutputAction::ExplainDiagnostic(idx) => {
                    if self.coach_allowed && self.coach.open {
                        if let Some(diag) = self.diagnostics.get(idx).cloned() {
                            let ctx = ui.ctx().clone();
                            self.submit_coach_request(
                                CoachMode::Explain,
                                String::new(),
                                Some(diag),
                                &ctx,
                            );
                        }
                    }
                }
            }
        }
    }

    fn render_code_pane(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let p = self.palette;
        let viewport_width = ctx.content_rect().width();
        let sidebar_reserve = if self.sidebar_open { 255.0 } else { 0.0 };
        let remaining = (viewport_width - sidebar_reserve).max(480.0);
        let default_width = remaining * 0.52;

        let read_only = self.is_read_only();
        let panel_frame = egui::Frame::NONE.fill(p.bg).inner_margin(Margin::ZERO);

        egui::Panel::left("code_editor_panel")
            .resizable(true)
            .default_size(default_width)
            .min_size(260.0)
            .frame(panel_frame)
            .show(ui, |ui| {
                // Crisp 1px right vertical rule separating Code from Render
                let rect = ui.max_rect();
                ui.painter().line_segment(
                    [
                        egui::pos2(rect.right() - 0.5, rect.top()),
                        egui::pos2(rect.right() - 0.5, rect.bottom()),
                    ],
                    p.rule(),
                );

                if let Some(external) = self.pending_external_contents.clone() {
                    egui::Frame::NONE
                        .fill(p.surface)
                        .inner_margin(Margin::symmetric(6, 3))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("File changed on disk while buffer has unsaved edits.");
                                if ui.button("[RELOAD]").clicked() {
                                    replace_code_with_undo(&ctx, &mut self.code, external.clone());
                                    self.last_disk_contents = external;
                                    self.dirty = false;
                                    self.pending_external_contents = None;
                                    self.wgsl_checker.check_now(&self.code);
                                    self.refresh_merged_diagnostics();
                                    self.trigger_current_build();
                                }
                                if ui.button("[KEEP]").clicked() {
                                    self.pending_external_contents = None;
                                }
                            });
                        });
                    thin_hrule(ui, p);
                }

                let req_focus = std::mem::take(&mut self.request_code_focus);
                let editor_result = show_code_editor(
                    ui,
                    &mut self.code,
                    read_only,
                    self.syntax_enabled,
                    &self.diagnostics,
                    &mut self.highlighter,
                    &mut self.autocomplete,
                    p,
                    self.pending_jump,
                    self.highlighted_line,
                    req_focus,
                );
                if editor_result.has_focus {
                    self.focused_pane = FocusedPane::Code;
                }
                if editor_result.changed {
                    self.dirty = self.code != self.last_disk_contents;
                    self.highlighted_line = None;
                    self.wgsl_checker.mark_dirty(Instant::now());
                }
                if editor_result.jump_applied {
                    self.pending_jump = None;
                }
                if let Some(lc) = editor_result.cursor_line_col {
                    self.cursor_line_col = lc;
                }
            });
    }

    fn render_preview_pane(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let p = self.palette;
        let central_frame = egui::Frame::NONE.fill(p.bg).inner_margin(Margin::ZERO);

        egui::CentralPanel::default()
            .frame(central_frame)
            .show(ui, |ui| {
                // Plain text transport + Loop + GIF export toolbar
                let mut export_clicked = false;
                egui::Frame::NONE
                    .inner_margin(Margin::symmetric(6, 3))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            let has_sketch = self.active_sketch.is_some();

                            let play_lbl = if self.playing { "[PAUSE]" } else { "[PLAY]" };
                            if ui
                                .add_enabled(has_sketch, egui::Button::new(play_lbl).frame(false))
                                .on_hover_text("Play / Pause (F5 or Ctrl/Cmd+P)")
                                .clicked()
                            {
                                self.toggle_play(&ctx);
                            }

                            if ui
                                .add_enabled(
                                    has_sketch,
                                    egui::Button::new("[RESTART]").frame(false),
                                )
                                .on_hover_text("Restart from frame 1 (Ctrl/Cmd+R)")
                                .clicked()
                            {
                                self.restart_sketch(&ctx);
                            }

                            if ui
                                .add_enabled(
                                    has_sketch && !self.playing,
                                    egui::Button::new("[STEP]").frame(false),
                                )
                                .on_hover_text("Step one frame while paused (F6)")
                                .clicked()
                            {
                                self.step_once(&ctx);
                            }

                            let loop_lbl = if self.loop_playback {
                                "[LOOP:ON]"
                            } else {
                                "[LOOP:OFF]"
                            };
                            if ui
                                .add(egui::Button::new(loop_lbl).frame(false))
                                .on_hover_text("Loop playback on sketch end (Ctrl/Cmd+L)")
                                .clicked()
                            {
                                self.toggle_loop();
                            }

                            ui.label(RichText::new("|").color(p.muted));

                            if self.gif_exporting {
                                ui.label(RichText::new("EXPORTING...").color(p.fg));
                            } else {
                                if ui
                                    .add_enabled(
                                        has_sketch,
                                        egui::Button::new("[EXPORT GIF]").frame(false),
                                    )
                                    .on_hover_text("Export GIF (Ctrl/Cmd+E)")
                                    .clicked()
                                {
                                    export_clicked = true;
                                }

                                if let Some(sketch) = &self.active_sketch {
                                    if let Some(cfg) = sketch.runner.gif_config() {
                                        let eff = match sketch.runner.duration() {
                                            Some(d) if d < cfg.frames => d,
                                            _ => cfg.frames,
                                        };
                                        ui.label(
                                            RichText::new(format!("{}fps/{}f", cfg.fps, eff))
                                                .color(p.muted)
                                                .small(),
                                        );
                                    } else {
                                        ui.label(RichText::new("fps:").color(p.muted).small());
                                        ui.add(
                                            DragValue::new(&mut self.export_fps)
                                                .range(1..=60)
                                                .speed(0.5),
                                        );
                                        ui.label(RichText::new("f:").color(p.muted).small());
                                        ui.add(
                                            DragValue::new(&mut self.export_frames)
                                                .range(1..=1000)
                                                .speed(1.0),
                                        );
                                    }
                                }
                            }

                            if let Some(preview) = &self.gif_preview {
                                let under = is_within_budget(preview.file_size);
                                let color = MonoPalette::gif_budget_color(under, p.dark_mode);
                                let pill = format!("[GIF {}/128KB]", format_kb(preview.file_size));
                                if ui
                                    .add(
                                        egui::Button::new(RichText::new(pill).color(color).small())
                                            .frame(false),
                                    )
                                    .on_hover_text("Open GIF export preview")
                                    .clicked()
                                {
                                    self.gif_preview_open = true;
                                }
                            }
                        });
                    });

                if export_clicked {
                    self.trigger_gif_export(&ctx);
                }

                thin_hrule(ui, p);

                // Live real-pixel canvas centered inside a crisp 1px monochrome frame
                let available = ui.available_size();
                let mut mouse_update: Option<(f32, f32, bool)> = None;
                if let Some(sketch) = &self.active_sketch {
                    if let Some(tex) = &sketch.texture {
                        let out = show_live_canvas(
                            ui,
                            available,
                            tex.id(),
                            (sketch.canvas_width, sketch.canvas_height),
                            sketch.runner.zoom(),
                            p.fg,
                        );
                        if out.clicked {
                            self.focused_pane = FocusedPane::Render;
                        }
                        mouse_update = out.mouse_update;
                    } else {
                        ui.allocate_ui_with_layout(
                            available,
                            egui::Layout::centered_and_justified(egui::Direction::TopDown),
                            |ui| {
                                ui.label(RichText::new("WAITING FOR FRAME 1...").color(p.muted));
                            },
                        );
                    }
                } else {
                    let msg = match &self.build_state {
                        BuildUiState::Building => "COMPILING SKETCH...",
                        _ => "SAVE SKETCH OR SELECT AN EXAMPLE.",
                    };
                    ui.allocate_ui_with_layout(
                        available,
                        egui::Layout::centered_and_justified(egui::Direction::TopDown),
                        |ui| {
                            ui.label(RichText::new(msg).color(p.muted));
                        },
                    );
                }
                if let Some((mx, my, pressed)) = mouse_update {
                    self.last_mouse_pos = Some((mx, my));
                    self.canvas_pointer_down = pressed;
                    if let Some(sketch) = self.active_sketch.as_mut() {
                        sketch.runner.set_mouse(mx, my, pressed);
                    }
                } else if self.canvas_pointer_down && !ctx.input(|i| i.pointer.primary_down()) {
                    self.canvas_pointer_down = false;
                    if let (Some(sketch), Some((mx, my))) =
                        (self.active_sketch.as_mut(), self.last_mouse_pos)
                    {
                        sketch.runner.set_mouse(mx, my, false);
                    }
                }
            });
    }
}

impl eframe::App for EditorApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        // Reactive check: track window focus/visibility for playback pause and update triggers.
        let (window_focused, window_minimized, window_occluded) = ctx.input(|i| {
            let vp = i.viewport();
            let focused = vp.focused.unwrap_or(i.focused);
            let minimized = vp.minimized.unwrap_or(false);
            let occluded = vp.occluded.unwrap_or(false);
            (focused, minimized, occluded)
        });
        let window_active = window_focused && !window_minimized;
        let window_visible = !window_minimized && !window_occluded;

        self.handle_global_shortcuts(&ctx);
        self.poll_watch_events(&ctx);
        self.poll_build_events(&ctx);
        self.poll_gif_events();
        self.poll_gif_optimize_events(&ctx);
        self.poll_coach_events(&ctx);
        self.poll_update_events(&ctx);
        self.check_update_triggers(&ctx, window_focused, window_visible);
        self.poll_wgsl_validation(&ctx);
        self.tick_playback(&ctx, window_active);
        self.sync_window_title(&ctx);

        // Fixed terminal-grid layout: top bar, bottom status line, output pane,
        // left explorer tree, center code pane, optional right Coach pane, live pixel render pane.
        self.render_top_bar(ui);
        self.render_status_line(ui, window_active);
        self.render_bottom_panel(ui);
        self.render_sidebar(ui);
        self.render_code_pane(ui);
        if self.coach_allowed && self.coach.open {
            let read_only = self.is_read_only();
            if let Some(action) = show_coach_panel(
                ui,
                &mut self.coach,
                read_only,
                self.syntax_enabled,
                self.palette,
            ) {
                self.handle_coach_action(action, &ctx);
            }
        }
        self.render_preview_pane(ui);

        if self.coach_allowed {
            if let Some(action) = show_coach_opt_in_dialog(&ctx, &mut self.coach, self.palette) {
                self.handle_coach_action(action, &ctx);
            }
        }

        let mut gif_preview_action = None;
        if let Some(preview) = &mut self.gif_preview {
            gif_preview_action = show_gif_preview_window(
                &ctx,
                preview,
                &mut self.gif_preview_open,
                window_active,
                self.palette,
            );
        }
        match gif_preview_action {
            Some(GifPreviewAction::Save) => self.save_gif_preview_dialog(),
            Some(
                action @ (GifPreviewAction::Reencode(_) | GifPreviewAction::FitTargetSize { .. }),
            ) => {
                self.schedule_gif_optimize(action, &ctx);
            }
            None => {}
        }

        if show_help_overlay(
            &ctx,
            &mut self.help_open,
            &self.plugins,
            self.palette,
            self.update_ui.is_manual_check_in_progress(),
        ) {
            self.trigger_manual_update_check(&ctx);
        }

        if let Some(action) = show_update_dialog(
            &ctx,
            &mut self.update_ui,
            &self.update_config.current_version,
            &self.update_config.install_target,
            self.dirty,
            self.palette,
        ) {
            self.handle_update_action(action, &ctx);
        }
    }

    fn on_exit(&mut self) {
        self.cancel_active_update_download();
        self.close_coach();
    }
}

impl Drop for EditorApp {
    fn drop(&mut self) {
        self.cancel_active_update_download();
        self.close_coach();
    }
}

/// Enforces a lowercase `.rs` extension on a sketch save path.
///
/// Leaves `.rs` unchanged, normalizes `.RS` to `.rs`, and appends `.rs` when
/// no `.rs` extension is present (preserving dots inside stems like `sketch.v2`).
pub fn ensure_rs_extension(path: PathBuf) -> PathBuf {
    let Some(file_name) = path.file_name() else {
        return path;
    };
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if ext == "rs" {
            return path;
        }
        if ext.eq_ignore_ascii_case("rs") {
            return path.with_extension("rs");
        }
    }
    let trailing_dot = {
        let name_lossy = file_name.to_string_lossy();
        name_lossy.ends_with('.') && name_lossy != "." && name_lossy != ".."
    };
    let mut os = path.into_os_string();
    if trailing_dot {
        os.push("rs");
    } else {
        os.push(".rs");
    }
    PathBuf::from(os)
}

/// Formats `path` for display, shortening a leading `home_dir` prefix to `~`.
pub fn shorten_path_with_home(path: &Path, home_dir: Option<&Path>) -> String {
    if let Some(home) = home_dir {
        if !home.as_os_str().is_empty() {
            if path == home {
                return "~".to_string();
            }
            if let Ok(rel) = path.strip_prefix(home) {
                return format!("~{}{}", std::path::MAIN_SEPARATOR, rel.display());
            }
        }
    }
    path.display().to_string()
}

fn shorten_path_for_display(path: &Path) -> String {
    shorten_path_with_home(path, dirs::home_dir().as_deref())
}

/// Truncates `display_path` from the left to at most `max_chars` characters,
/// prefixing with `...` and snapping forward to a path separator when possible
/// so trailing folder/file names remain readable.
pub fn truncate_path_left(display_path: &str, max_chars: usize) -> String {
    let total = display_path.chars().count();
    if total <= max_chars {
        return display_path.to_string();
    }
    if max_chars <= 3 {
        return ".".repeat(max_chars);
    }
    let keep = max_chars - 3;
    let skip = total - keep;
    let tail_start = display_path
        .char_indices()
        .nth(skip)
        .map(|(idx, _)| idx)
        .unwrap_or(display_path.len());
    let tail = &display_path[tail_start..];
    if let Some(sep_pos) = tail.find(['/', '\\']) {
        let after_sep = &tail[sep_pos..];
        if after_sep.len() > 1 {
            return format!("...{after_sep}");
        }
    }
    format!("...{tail}")
}

fn paths_match(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

/// Returns `true` when plain `[SAVE]` (`Ctrl/Cmd+S`) should prompt with a Save As
/// dialog instead of silently writing in place.
///
/// The first save of the default starter (`untitled.rs`) prompts for a name so
/// users do not unknowingly overwrite the app-data starter file; sketches opened
/// from any other path keep saving in place.
pub fn should_save_prompt_for_path(
    active_path: Option<&Path>,
    default_untitled_path: Option<&Path>,
    default_untitled_confirmed: bool,
) -> bool {
    let Some(active) = active_path else {
        return true;
    };
    if default_untitled_confirmed {
        return false;
    }
    default_untitled_path.is_some_and(|default_path| paths_match(active, default_path))
}

fn suggested_save_as_file_name(document: Option<&DocumentSource>) -> String {
    match document {
        Some(DocumentSource::UserFile(path)) => path
            .file_name()
            .map(|n| ensure_rs_extension(PathBuf::from(n)))
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "untitled.rs".to_string()),
        Some(DocumentSource::ReadOnlyExample(ex)) => format!("{}.rs", ex.id),
        None => "untitled.rs".to_string(),
    }
}

fn default_save_as_directory(
    active_path: Option<&Path>,
    default_untitled_path: &Path,
    my_sketches_dir: Option<&Path>,
    default_sketches_dir: &Path,
) -> Option<PathBuf> {
    if let Some(path) = active_path {
        if !paths_match(path, default_untitled_path) {
            if let Some(parent) = path.parent().filter(|p| p.is_dir()) {
                return Some(parent.to_path_buf());
            }
        }
    }
    if let Some(dir) = my_sketches_dir.filter(|d| d.is_dir()) {
        return Some(dir.to_path_buf());
    }
    if default_sketches_dir.is_dir() {
        return Some(default_sketches_dir.to_path_buf());
    }
    active_path
        .and_then(Path::parent)
        .filter(|p| p.is_dir())
        .map(Path::to_path_buf)
}

fn resolve_startup_file(
    initial_path: Option<PathBuf>,
    last_open_file: Option<&Path>,
    default_untitled_path: &Path,
) -> Option<PathBuf> {
    if let Some(path) = initial_path {
        return Some(path);
    }
    if let Some(last) = last_open_file {
        if last.is_file() && !paths_match(last, default_untitled_path) {
            return Some(last.to_path_buf());
        }
    }
    None
}

fn format_window_title(document: Option<&DocumentSource>, dirty: bool) -> String {
    format_window_title_with_home(document, dirty, dirs::home_dir().as_deref())
}

fn format_window_title_with_home(
    document: Option<&DocumentSource>,
    dirty: bool,
    home_dir: Option<&Path>,
) -> String {
    match document {
        Some(DocumentSource::UserFile(path)) => {
            let short = shorten_path_with_home(path, home_dir);
            let dirty_mark = if dirty { " *" } else { "" };
            format!("Hipparchia Editor - {short}{dirty_mark}")
        }
        Some(DocumentSource::ReadOnlyExample(ex)) => {
            format!("Hipparchia Editor - {}.rs [RO]", ex.id)
        }
        None => "Hipparchia Editor".to_string(),
    }
}

fn reveal_button_tooltip() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "Reveal in Finder"
    }
    #[cfg(target_os = "windows")]
    {
        "Show in File Explorer"
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        "Open folder in file manager"
    }
}

fn reveal_in_file_manager(path: &Path) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let mut cmd = Command::new("/usr/bin/open");
        if path.exists() {
            cmd.arg("-R").arg(path);
        } else if let Some(parent) = path.parent().filter(|p| p.is_dir()) {
            cmd.arg(parent);
        } else {
            return Err(format!("File does not exist on disk: {}", path.display()));
        }
        cmd.spawn()
            .map(|_| ())
            .map_err(|e| format!("Could not reveal {} in Finder: {e}", path.display()))
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        let target_path = if path.exists() {
            path
        } else if let Some(parent) = path.parent().filter(|p| p.is_dir()) {
            parent
        } else {
            return Err(format!("File does not exist on disk: {}", path.display()));
        };
        let raw = target_path.display().to_string();
        let cleaned = raw.strip_prefix(r"\\?\").unwrap_or(&raw).replace('"', "");
        let mut cmd = Command::new("explorer.exe");
        if target_path.is_dir() {
            cmd.arg(&cleaned);
        } else {
            cmd.raw_arg(format!("/select,\"{cleaned}\""));
        }
        cmd.spawn()
            .map(|_| ())
            .map_err(|e| format!("Could not show {} in File Explorer: {e}", path.display()))
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let folder = if path.is_dir() {
            path
        } else {
            path.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
        };
        if !folder.is_dir() {
            return Err(format!(
                "Folder does not exist on disk: {}",
                folder.display()
            ));
        }
        Command::new("xdg-open")
            .arg(folder)
            .spawn()
            .map(|_| ())
            .map_err(|e| format!("Could not open folder {}: {e}", folder.display()))
    }
}

/// Returns `true` when the desktop window transitions from unfocused to focused
/// or from hidden/minimized/occluded to visible (ignoring the initial first-frame sample).
fn window_regained_attention(
    prev_focused: Option<bool>,
    prev_visible: Option<bool>,
    focused: bool,
    visible: bool,
) -> bool {
    (prev_focused == Some(false) && focused) || (prev_visible == Some(false) && visible)
}

/// Keeps exact `desired` size when it fits inside `bounds`; otherwise scales
/// uniformly down so the full canvas remains visible without clipping.
fn fit_preserving_aspect(desired: Vec2, bounds: Vec2) -> Vec2 {
    if desired.x <= 0.0 || desired.y <= 0.0 || bounds.x <= 0.0 || bounds.y <= 0.0 {
        return desired.max(Vec2::splat(1.0));
    }
    let scale = (bounds.x / desired.x).min(bounds.y / desired.y).min(1.0);
    desired * scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_preserving_aspect_keeps_exact_zoom_when_it_fits() {
        let size = fit_preserving_aspect(Vec2::new(512.0, 512.0), Vec2::new(700.0, 600.0));
        assert_eq!(size, Vec2::new(512.0, 512.0));
    }

    #[test]
    fn fit_preserving_aspect_scales_down_proportionally_when_constrained() {
        let size = fit_preserving_aspect(Vec2::new(512.0, 256.0), Vec2::new(256.0, 500.0));
        assert_eq!(size, Vec2::new(256.0, 128.0));
    }

    #[test]
    fn launch_options_parses_path_export_gif_no_ai_and_no_update_check_flags() {
        let opts = LaunchOptions::from_args([
            "hipparchia-editor",
            "examples/dither.rs",
            "--export-gif",
            "/tmp/out.gif",
            "--no-ai",
            "--no-update-check",
        ]);
        assert_eq!(opts.initial_path, Some(PathBuf::from("examples/dither.rs")));
        assert_eq!(opts.auto_export_gif, Some(PathBuf::from("/tmp/out.gif")));
        assert!(opts.no_ai);
        assert!(opts.no_update_check);

        let default_settings = EditorSettings::default();
        assert!(!opts.coach_allowed(&default_settings));
        assert!(!opts.update_check_allowed(&default_settings));

        let normal_opts = LaunchOptions::from_args(["hipparchia-editor"]);
        assert!(normal_opts.coach_allowed(&default_settings));
        assert!(normal_opts.update_check_allowed(&default_settings));

        let locked_settings = EditorSettings {
            ai_disabled: true,
            update_check_disabled: true,
            ..EditorSettings::default()
        };
        assert!(!normal_opts.coach_allowed(&locked_settings));
        assert!(!normal_opts.update_check_allowed(&locked_settings));
    }

    #[test]
    fn window_regained_attention_detects_focus_and_visibility_transitions_only() {
        // Initial frame sample does not count as a regain.
        assert!(!window_regained_attention(None, None, true, true));
        assert!(!window_regained_attention(None, None, false, true));

        // Staying focused/visible or losing focus/visibility does not trigger.
        assert!(!window_regained_attention(
            Some(true),
            Some(true),
            true,
            true
        ));
        assert!(!window_regained_attention(
            Some(true),
            Some(true),
            false,
            true
        ));
        assert!(!window_regained_attention(
            Some(true),
            Some(true),
            false,
            false
        ));

        // Regaining focus or visibility after losing it triggers.
        assert!(window_regained_attention(
            Some(false),
            Some(true),
            true,
            true
        ));
        assert!(window_regained_attention(
            Some(false),
            Some(false),
            false,
            true
        ));
        assert!(window_regained_attention(
            Some(false),
            Some(false),
            true,
            true
        ));
    }

    #[test]
    fn all_five_builtin_plugins_register_panes_commands_and_keybindings() {
        let mut reg = PluginRegistry::default();
        reg.register_plugin(&SyntaxPlugin);
        reg.register_plugin(&AutocompletePlugin);
        reg.register_plugin(&ExplorerPlugin);
        reg.register_plugin(&OutputPlugin);
        reg.register_plugin(&GifExportPlugin);

        let ids: Vec<&str> = reg.plugins().iter().map(|(id, _)| *id).collect();
        assert_eq!(
            ids,
            vec!["syntax", "autocomplete", "explorer", "output", "gif-export"]
        );
        assert!(reg.panes().len() >= 3);
        assert!(reg.commands().len() >= 8);
        assert!(reg.keybindings().len() >= 10);
    }

    #[test]
    fn live_canvas_texture_options_use_nearest_filtering() {
        assert_eq!(
            CANVAS_TEXTURE_OPTIONS.magnification,
            egui::TextureFilter::Nearest
        );
        assert_eq!(
            CANVAS_TEXTURE_OPTIONS.minification,
            egui::TextureFilter::Nearest
        );
        assert_eq!(CANVAS_TEXTURE_OPTIONS.mipmap_mode, None);
    }

    #[test]
    fn ensure_rs_extension_appends_or_normalizes_rs() {
        assert_eq!(
            ensure_rs_extension(PathBuf::from("sketches").join("waves.rs")),
            PathBuf::from("sketches").join("waves.rs")
        );
        assert_eq!(
            ensure_rs_extension(PathBuf::from("sketches").join("waves.RS")),
            PathBuf::from("sketches").join("waves.rs")
        );
        assert_eq!(
            ensure_rs_extension(PathBuf::from("sketches").join("waves")),
            PathBuf::from("sketches").join("waves.rs")
        );
        assert_eq!(
            ensure_rs_extension(PathBuf::from("sketches").join("waves.v2")),
            PathBuf::from("sketches").join("waves.v2.rs")
        );
        assert_eq!(
            ensure_rs_extension(PathBuf::from("sketches").join("waves.")),
            PathBuf::from("sketches").join("waves.rs")
        );
    }

    #[test]
    fn shorten_path_with_home_replaces_prefix_only_at_boundary() {
        let home = PathBuf::from("users").join("alice");
        let inside = home
            .join("Library")
            .join("Application Support")
            .join("hipparchia-editor")
            .join("sketches")
            .join("untitled.rs");
        let sep = std::path::MAIN_SEPARATOR;
        assert_eq!(
            shorten_path_with_home(&inside, Some(&home)),
            format!(
                "~{sep}Library{sep}Application Support{sep}hipparchia-editor{sep}sketches{sep}untitled.rs"
            )
        );
        assert_eq!(shorten_path_with_home(&home, Some(&home)), "~");

        // Must not partially match sibling home directories like `alice2`.
        let sibling = PathBuf::from("users").join("alice2").join("sketch.rs");
        assert_eq!(
            shorten_path_with_home(&sibling, Some(&home)),
            sibling.display().to_string()
        );
        assert_eq!(
            shorten_path_with_home(&inside, None),
            inside.display().to_string()
        );
    }

    #[test]
    fn truncate_path_left_preserves_short_paths_and_snaps_long_paths() {
        let short = "~/sketches/waves.rs";
        assert_eq!(truncate_path_left(short, 40), short);

        let long = "~/Library/Application Support/hipparchia-editor/sketches/untitled.rs";
        let truncated = truncate_path_left(long, 48);
        assert_eq!(truncated, ".../hipparchia-editor/sketches/untitled.rs");
        assert!(truncated.chars().count() <= 48);

        // Long filename with no separator in kept tail still fits budget and handles UTF-8.
        let utf8 = "~/dir/café_very_long_sketch_name.rs";
        let tight = truncate_path_left(utf8, 18);
        assert!(tight.starts_with("..."));
        assert!(tight.ends_with(".rs"));
        assert!(tight.chars().count() <= 18);

        assert_eq!(truncate_path_left(long, 3), "...");
        assert_eq!(truncate_path_left(long, 0), "");
    }

    #[test]
    fn should_save_prompt_prompts_only_for_unconfirmed_default_or_missing_path() {
        let default_untitled = PathBuf::from("app_data")
            .join("hipparchia-editor")
            .join("sketches")
            .join("untitled.rs");
        let named_in_default_dir = PathBuf::from("app_data")
            .join("hipparchia-editor")
            .join("sketches")
            .join("waves.rs");
        let untitled_elsewhere = PathBuf::from("projects").join("untitled.rs");

        // No active file -> prompt
        assert!(should_save_prompt_for_path(
            None,
            Some(&default_untitled),
            false
        ));
        // First save on default untitled.rs -> prompt
        assert!(should_save_prompt_for_path(
            Some(&default_untitled),
            Some(&default_untitled),
            false
        ));
        // User explicitly confirmed saving to default untitled.rs -> save in place
        assert!(!should_save_prompt_for_path(
            Some(&default_untitled),
            Some(&default_untitled),
            true
        ));
        // Named file in default sketches dir -> save in place
        assert!(!should_save_prompt_for_path(
            Some(&named_in_default_dir),
            Some(&default_untitled),
            false
        ));
        // User's own untitled.rs in another folder -> save in place
        assert!(!should_save_prompt_for_path(
            Some(&untitled_elsewhere),
            Some(&default_untitled),
            false
        ));
    }

    #[test]
    fn default_save_as_directory_prefers_file_parent_then_my_sketches_then_default() {
        let temp = tempfile::tempdir().expect("tempdir");
        let default_dir = temp.path().join("default_sketches");
        let my_dir = temp.path().join("my_sketches");
        let custom_dir = temp.path().join("custom");
        fs::create_dir_all(&default_dir).expect("mkdir default");
        fs::create_dir_all(&my_dir).expect("mkdir my");
        fs::create_dir_all(&custom_dir).expect("mkdir custom");

        let default_untitled = default_dir.join("untitled.rs");
        let custom_file = custom_dir.join("orbit.rs");

        // Default untitled.rs without My Sketches -> default sketches folder.
        assert_eq!(
            default_save_as_directory(
                Some(&default_untitled),
                &default_untitled,
                None,
                &default_dir
            ),
            Some(default_dir.clone())
        );
        // Default untitled.rs with My Sketches configured -> My Sketches folder.
        assert_eq!(
            default_save_as_directory(
                Some(&default_untitled),
                &default_untitled,
                Some(&my_dir),
                &default_dir
            ),
            Some(my_dir.clone())
        );
        // Custom user file -> its own parent directory.
        assert_eq!(
            default_save_as_directory(
                Some(&custom_file),
                &default_untitled,
                Some(&my_dir),
                &default_dir
            ),
            Some(custom_dir)
        );
    }

    #[test]
    fn resolve_startup_file_prefers_cli_then_existing_last_open_non_default() {
        let temp = tempfile::tempdir().expect("tempdir");
        let default_untitled = temp.path().join("untitled.rs");
        let saved = temp.path().join("waves.rs");
        let missing = temp.path().join("deleted.rs");
        let cli = temp.path().join("cli.rs");
        fs::write(&default_untitled, DEFAULT_SKETCH_SOURCE).expect("write default");
        fs::write(&saved, DEFAULT_SKETCH_SOURCE).expect("write saved");

        assert_eq!(
            resolve_startup_file(Some(cli.clone()), Some(&saved), &default_untitled),
            Some(cli)
        );
        assert_eq!(
            resolve_startup_file(None, Some(&saved), &default_untitled),
            Some(saved)
        );
        // Default untitled.rs falls back to None so ensure_default_sketch_file runs.
        assert_eq!(
            resolve_startup_file(None, Some(&default_untitled), &default_untitled),
            None
        );
        // Missing file falls back to None.
        assert_eq!(
            resolve_startup_file(None, Some(&missing), &default_untitled),
            None
        );
    }

    #[test]
    fn format_window_title_shows_shortened_path_and_dirty_flag() {
        let home = PathBuf::from("users").join("alice");
        let sketch = home.join("sketches").join("waves.rs");
        let sep = std::path::MAIN_SEPARATOR;
        let doc = DocumentSource::UserFile(sketch);

        assert_eq!(
            format_window_title_with_home(Some(&doc), false, Some(&home)),
            format!("Hipparchia Editor - ~{sep}sketches{sep}waves.rs")
        );
        assert_eq!(
            format_window_title_with_home(Some(&doc), true, Some(&home)),
            format!("Hipparchia Editor - ~{sep}sketches{sep}waves.rs *")
        );
        assert_eq!(
            format_window_title_with_home(None, false, Some(&home)),
            "Hipparchia Editor"
        );
    }

    fn new_test_app(cache_root: PathBuf) -> EditorApp {
        let (build_tx, build_rx) = mpsc::channel();
        let (watch_tx, watch_rx) = mpsc::channel();
        let (gif_tx, gif_rx) = mpsc::channel();
        let (gif_opt_tx, gif_opt_rx) = mpsc::channel();
        let (coach_tx, coach_rx) = mpsc::channel();
        let (update_tx, update_rx) = mpsc::channel();
        let default_untitled_path = cache_root.join("untitled.rs");

        EditorApp {
            dark_mode: true,
            palette: MonoPalette::for_mode(true),
            plugins: PluginRegistry::default(),
            focused_pane: FocusedPane::Code,
            request_code_focus: false,
            help_open: false,
            document: None,
            default_untitled_path,
            default_untitled_confirmed: false,
            last_window_title: String::new(),
            code: String::new(),
            last_disk_contents: String::new(),
            dirty: false,
            pending_external_contents: None,
            io_error: None,
            cursor_line_col: (1, 1),
            settings: EditorSettings::default(),
            sidebar_open: false,
            explorer_state: ExplorerState::default(),
            user_sketches: Vec::new(),
            bundled_assets_dir: None,
            syntax_enabled: true,
            highlighter: RustSyntaxHighlighter::default(),
            autocomplete: AutocompleteState::default(),
            wgsl_checker: LiveWgslChecker::default(),
            compiler_diagnostics: Vec::new(),
            diagnostics: Vec::new(),
            pending_jump: None,
            highlighted_line: None,
            toolchain_status: ToolchainStatus::Error("test harness".to_string()),
            compiler_config: CompilerConfig {
                cache_root,
                ..CompilerConfig::default()
            },
            build_worker: None,
            build_tx,
            build_rx,
            build_state: BuildUiState::Idle,
            compiler_output: String::new(),
            sketch_logs: VecDeque::new(),
            sketch_generation: 0,
            latest_requested_build_id: 0,
            latest_applied_build_id: 0,
            test_build_requests: Some(Vec::new()),
            test_next_build_id: 1,
            output_state: OutputPaneState::default(),
            watcher: None,
            watch_tx,
            watch_rx,
            active_sketch: None,
            runtime_error: None,
            playing: true,
            loop_playback: true,
            paused_at_duration: false,
            last_step_tick: None,
            accumulator: Duration::ZERO,
            frame_timestamps: VecDeque::new(),
            last_mouse_pos: None,
            canvas_pointer_down: false,
            export_fps: DEFAULT_EXPORT_FPS,
            export_frames: DEFAULT_EXPORT_FRAMES,
            gif_exporting: false,
            gif_export_error: None,
            gif_tx,
            gif_rx,
            gif_opt_tx,
            gif_opt_rx,
            gif_opt_in_flight: false,
            gif_opt_pending: None,
            gif_preview: None,
            gif_preview_open: false,
            pending_auto_export_gif: None,
            coach_allowed: false,
            coach: CoachPaneState::default(),
            coach_sidecar: None,
            coach_opencode_session: new_shared_opencode_session(),
            coach_tx,
            coach_rx,
            update_config: UpdateConfig::runtime(),
            update_ui: UpdateUiState::default(),
            update_tx,
            update_rx,
            no_update_check: true,
            update_check_in_flight: false,
            last_focus_update_check: None,
            last_update_check_attempt: None,
            prev_window_focused: None,
            prev_window_visible: None,
        }
    }

    fn compiled_test_wasms() -> &'static (Vec<u8>, Vec<u8>) {
        use crate::compiler::compile_sketch;
        use std::sync::OnceLock;

        static WASMS: OnceLock<(Vec<u8>, Vec<u8>)> = OnceLock::new();
        WASMS.get_or_init(|| {
            let toolchain = match ToolchainResolver::default().resolve() {
                ToolchainStatus::Ready(tc) => tc,
                other => panic!("expected wasm32-unknown-unknown toolchain, got {other:?}"),
            };
            let temp = tempfile::tempdir().expect("tempdir");
            let config = CompilerConfig {
                cache_root: temp.path().join("cache"),
                ..CompilerConfig::default()
            };
            let dark_path = temp.path().join("dark.rs");
            let bright_path = temp.path().join("bright.rs");
            fs::write(
                &dark_path,
                "use hipparchia::prelude::*;\nfn draw() { size(8, 8); background(0); }\nsketch!(fn draw);\n",
            )
            .expect("write dark.rs");
            fs::write(
                &bright_path,
                "use hipparchia::prelude::*;\nfn draw() { size(8, 8); background(127); }\nsketch!(fn draw);\n",
            )
            .expect("write bright.rs");

            let dark = compile_sketch(&toolchain, &config, &dark_path)
                .expect("compile dark sketch")
                .wasm_bytes;
            let bright = compile_sketch(&toolchain, &config, &bright_path)
                .expect("compile bright sketch")
                .wasm_bytes;
            (dark, bright)
        })
    }

    #[test]
    fn load_sketch_while_compile_in_flight_ignores_stale_results_and_applies_new_load() {
        let temp = tempfile::tempdir().expect("tempdir");
        let ctx = egui::Context::default();
        let (dark_wasm, bright_wasm) = compiled_test_wasms();
        let mut app = new_test_app(temp.path().join("cache"));

        let path_a = temp.path().join("a.rs");
        let path_b = temp.path().join("b.rs");

        // Load sketch A -> build 1 in flight for generation 1.
        app.load_sketch(
            DocumentSource::UserFile(path_a.clone()),
            "// sketch A\n".to_string(),
            None,
        );
        let (req_a, gen_a, _) = app.test_build_requests.as_ref().unwrap()[0].clone();
        assert_eq!(gen_a, 1);
        assert_eq!(app.build_state, BuildUiState::Building);

        // Before sketch A finishes compiling, load sketch B -> generation 2.
        app.load_sketch(
            DocumentSource::UserFile(path_b.clone()),
            "// sketch B\n".to_string(),
            None,
        );
        let (req_b, gen_b, _) = app.test_build_requests.as_ref().unwrap()[1].clone();
        assert_eq!(gen_b, 2);
        assert_eq!(app.code, "// sketch B\n");
        assert!(!app.dirty);
        assert!(app.active_sketch.is_none());
        assert_eq!(app.build_state, BuildUiState::Building);

        // Stale events from sketch A (Started, Failed, Succeeded) must all be ignored.
        app.build_tx
            .send(BuildEvent::Started {
                request_id: req_a,
                generation: gen_a,
                sketch_path: path_a.clone(),
            })
            .unwrap();
        app.build_tx
            .send(BuildEvent::Failed {
                request_id: req_a,
                generation: gen_a,
                sketch_path: path_a.clone(),
                summary: "stale failure".to_string(),
                output: "stale error output".to_string(),
                diagnostics: vec![CompilerDiagnostic {
                    severity: crate::diagnostics::DiagnosticSeverity::Error,
                    code: Some("E0308".to_string()),
                    message: "stale".to_string(),
                    label: None,
                    notes: Vec::new(),
                    line_start: 1,
                    line_end: 1,
                    column_start: 1,
                    column_end: 2,
                    rendered: "stale".to_string(),
                }],
                duration: Duration::from_millis(10),
            })
            .unwrap();
        app.build_tx
            .send(BuildEvent::Succeeded {
                request_id: req_a,
                generation: gen_a,
                sketch_path: path_a,
                assets_dir: temp.path().to_path_buf(),
                wasm_bytes: dark_wasm.clone(),
                output: "stale ok".to_string(),
                diagnostics: Vec::new(),
                duration: Duration::from_millis(10),
            })
            .unwrap();

        app.poll_build_events(&ctx);
        assert!(
            app.active_sketch.is_none(),
            "stale compile result must not replace preview of newer load"
        );
        assert_eq!(app.build_state, BuildUiState::Building);
        assert!(app.compiler_diagnostics.is_empty());
        assert!(app.compiler_output.is_empty());

        // Matching result for sketch B applies cleanly and populates the live preview.
        app.build_tx
            .send(BuildEvent::Succeeded {
                request_id: req_b,
                generation: gen_b,
                sketch_path: path_b,
                assets_dir: temp.path().to_path_buf(),
                wasm_bytes: bright_wasm.clone(),
                output: String::new(),
                diagnostics: Vec::new(),
                duration: Duration::from_millis(25),
            })
            .unwrap();
        app.poll_build_events(&ctx);

        let sketch = app
            .active_sketch
            .as_ref()
            .expect("sketch B should be active");
        assert!(sketch.texture.is_some());
        assert_eq!(sketch.runner.frame().rgba[0], 255);
        assert!(matches!(app.build_state, BuildUiState::Ready { .. }));
    }

    #[test]
    fn load_sketch_with_same_text_as_before_resets_runtime_and_triggers_compile() {
        let temp = tempfile::tempdir().expect("tempdir");
        let ctx = egui::Context::default();
        let (dark_wasm, _) = compiled_test_wasms();
        let mut app = new_test_app(temp.path().join("cache"));

        let same_text =
            "use hipparchia::prelude::*;\nfn draw() { background(0); }\nsketch!(fn draw);\n";
        let path_a = temp.path().join("first.rs");
        let path_b = temp.path().join("second.rs");

        app.load_sketch(
            DocumentSource::UserFile(path_a.clone()),
            same_text.to_string(),
            None,
        );
        let (req1, gen1, _) = app.test_build_requests.as_ref().unwrap()[0].clone();
        app.build_tx
            .send(BuildEvent::Succeeded {
                request_id: req1,
                generation: gen1,
                sketch_path: path_a,
                assets_dir: temp.path().to_path_buf(),
                wasm_bytes: dark_wasm.clone(),
                output: String::new(),
                diagnostics: Vec::new(),
                duration: Duration::from_millis(12),
            })
            .unwrap();
        app.poll_build_events(&ctx);
        assert!(app.active_sketch.is_some());
        assert!(matches!(app.build_state, BuildUiState::Ready { .. }));

        // Load another file with the exact same source text.
        app.load_sketch(
            DocumentSource::UserFile(path_b.clone()),
            same_text.to_string(),
            None,
        );
        let reqs = app.test_build_requests.as_ref().unwrap();
        assert_eq!(
            reqs.len(),
            2,
            "loading identical text must still trigger a compile"
        );
        assert_eq!(reqs[1].1, gen1 + 1);
        assert_eq!(reqs[1].2, path_b);
        assert!(app.active_sketch.is_none());
        assert!(!app.dirty);
        assert_eq!(app.build_state, BuildUiState::Building);
    }

    #[test]
    fn load_sketch_after_error_state_clears_errors_and_triggers_compile() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut app = new_test_app(temp.path().join("cache"));

        app.dirty = true;
        app.playing = false;
        app.paused_at_duration = true;
        app.io_error = Some("previous io error".to_string());
        app.runtime_error = Some("previous panic".to_string());
        app.gif_export_error = Some("previous gif error".to_string());
        app.compiler_output = "error[E0308]: mismatched types".to_string();
        app.sketch_logs.push_back("old log line".to_string());
        app.compiler_diagnostics.push(CompilerDiagnostic {
            severity: crate::diagnostics::DiagnosticSeverity::Error,
            code: Some("E0308".to_string()),
            message: "mismatched types".to_string(),
            label: None,
            notes: Vec::new(),
            line_start: 1,
            line_end: 1,
            column_start: 1,
            column_end: 2,
            rendered: "error".to_string(),
        });
        app.refresh_merged_diagnostics();
        app.build_state = BuildUiState::Failed {
            summary: "Build failed (1 error)".to_string(),
            duration: Duration::from_millis(50),
        };

        let next_path = temp.path().join("clean.rs");
        app.load_sketch(
            DocumentSource::UserFile(next_path.clone()),
            "use hipparchia::prelude::*;\r\nfn draw() { background(0); }\r\nsketch!(fn draw);\r\n"
                .to_string(),
            None,
        );

        assert_eq!(
            app.code,
            "use hipparchia::prelude::*;\nfn draw() { background(0); }\nsketch!(fn draw);\n"
        );
        assert_eq!(app.last_disk_contents, app.code);
        assert!(!app.dirty);
        assert!(app.playing);
        assert!(!app.paused_at_duration);
        assert!(app.io_error.is_none());
        assert!(app.runtime_error.is_none());
        assert!(app.gif_export_error.is_none());
        assert!(app.compiler_output.is_empty());
        assert!(app.compiler_diagnostics.is_empty());
        assert!(app.diagnostics.is_empty());
        assert!(app.sketch_logs.is_empty());
        assert!(app.active_sketch.is_none());
        assert_eq!(app.build_state, BuildUiState::Building);
        assert_eq!(app.test_build_requests.as_ref().unwrap().len(), 1);
        assert_eq!(app.test_build_requests.as_ref().unwrap()[0].2, next_path);
    }

    #[test]
    fn open_file_and_open_example_share_load_sketch_reset_and_build_trigger() {
        let temp = tempfile::tempdir().expect("tempdir");
        let ctx = egui::Context::default();
        let (dark_wasm, _) = compiled_test_wasms();
        let mut app = new_test_app(temp.path().join("cache"));

        let user_path = temp.path().join("user_sketch.rs");
        fs::write(&user_path, "// user sketch\n").expect("write user sketch");
        app.open_file_inner(user_path.clone(), &ctx, false);
        assert_eq!(app.active_user_path(), Some(user_path.as_path()));
        assert!(app.watcher.is_some());
        assert!(!app.dirty);
        assert_eq!(app.build_state, BuildUiState::Building);
        let (req1, gen1, _) = app.test_build_requests.as_ref().unwrap()[0].clone();

        app.build_tx
            .send(BuildEvent::Succeeded {
                request_id: req1,
                generation: gen1,
                sketch_path: user_path,
                assets_dir: temp.path().to_path_buf(),
                wasm_bytes: dark_wasm.clone(),
                output: String::new(),
                diagnostics: Vec::new(),
                duration: Duration::from_millis(10),
            })
            .unwrap();
        app.poll_build_events(&ctx);
        assert!(app.active_sketch.is_some());

        let example = crate::library::BUNDLED_EXAMPLES
            .first()
            .expect("bundled examples exist");
        app.open_example(example);
        assert!(app.is_read_only());
        assert!(app.watcher.is_none());
        assert!(app.active_sketch.is_none());
        assert!(!app.dirty);
        assert_eq!(app.sketch_generation, gen1 + 1);
        assert_eq!(app.build_state, BuildUiState::Building);
        assert_eq!(app.test_build_requests.as_ref().unwrap().len(), 2);
    }

    #[test]
    fn save_as_write_and_switch_uses_load_sketch_and_preserves_save_as_state() {
        let temp = tempfile::tempdir().expect("tempdir");
        let ctx = egui::Context::default();
        let (dark_wasm, _) = compiled_test_wasms();
        let mut app = new_test_app(temp.path().join("cache"));

        // Start from a running sketch with dirty edits.
        let orig_path = temp.path().join("orig.rs");
        app.load_sketch(
            DocumentSource::UserFile(orig_path.clone()),
            "// orig\n".to_string(),
            None,
        );
        let (req1, gen1, _) = app.test_build_requests.as_ref().unwrap()[0].clone();
        app.build_tx
            .send(BuildEvent::Succeeded {
                request_id: req1,
                generation: gen1,
                sketch_path: orig_path,
                assets_dir: temp.path().to_path_buf(),
                wasm_bytes: dark_wasm.clone(),
                output: String::new(),
                diagnostics: Vec::new(),
                duration: Duration::from_millis(10),
            })
            .unwrap();
        app.poll_build_events(&ctx);
        assert!(app.active_sketch.is_some());

        app.code = "// saved copy\n".to_string();
        app.dirty = true;

        // Save As to a new path (pre-set last_open_file so test does not touch user settings file).
        let dest_path = temp.path().join("saved_copy.rs");
        app.settings.last_open_file = Some(dest_path.clone());
        app.write_and_switch_to_path(dest_path.clone(), &ctx);

        assert_eq!(fs::read_to_string(&dest_path).unwrap(), "// saved copy\n");
        assert_eq!(app.active_user_path(), Some(dest_path.as_path()));
        assert!(!app.dirty);
        assert!(!app.default_untitled_confirmed);
        assert!(app.active_sketch.is_none());
        assert!(app.watcher.is_some());
        assert_eq!(app.sketch_generation, gen1 + 1);
        assert_eq!(app.build_state, BuildUiState::Building);
        assert_eq!(app.test_build_requests.as_ref().unwrap().len(), 2);
        assert_eq!(app.test_build_requests.as_ref().unwrap()[1].2, dest_path);

        // Save As over default_untitled_path sets default_untitled_confirmed = true.
        let untitled_path = app.default_untitled_path.clone();
        fs::create_dir_all(untitled_path.parent().unwrap()).unwrap();
        app.settings.last_open_file = None;
        app.write_and_switch_to_path(untitled_path.clone(), &ctx);
        assert!(app.default_untitled_confirmed);
        assert_eq!(app.active_user_path(), Some(untitled_path.as_path()));
        assert_eq!(app.sketch_generation, gen1 + 2);
    }

    #[test]
    fn map_canvas_mouse_uses_top_left_origin_canvas_pixels_and_clamps() {
        // Letterboxed & zoomed canvas image rect positioned at (100, 50) with display size 256x128
        // representing a 64x32 canvas (4x scale).
        let rect = egui::Rect::from_min_size(egui::pos2(100.0, 50.0), egui::vec2(256.0, 128.0));

        // Top-left corner -> (0, 0)
        assert_eq!(
            map_canvas_mouse(egui::pos2(100.0, 50.0), rect, 64, 32),
            Some((0.0, 0.0))
        );
        // Middle of first pixel (0, 0): 2px into a 4px-wide displayed pixel -> (0.5, 0.5)
        assert_eq!(
            map_canvas_mouse(egui::pos2(102.0, 52.0), rect, 64, 32),
            Some((0.5, 0.5))
        );
        // Bottom-right corner -> (width, height)
        assert_eq!(
            map_canvas_mouse(egui::pos2(356.0, 178.0), rect, 64, 32),
            Some((64.0, 32.0))
        );
        // Outside rect clamps to canvas edges
        assert_eq!(
            map_canvas_mouse(egui::pos2(80.0, 200.0), rect, 64, 32),
            Some((0.0, 32.0))
        );
        assert_eq!(
            map_canvas_mouse(egui::pos2(400.0, 10.0), rect, 64, 32),
            Some((64.0, 0.0))
        );
        // Zero-sized rect returns None
        let empty = egui::Rect::from_min_size(egui::pos2(100.0, 50.0), egui::vec2(0.0, 128.0));
        assert_eq!(
            map_canvas_mouse(egui::pos2(100.0, 50.0), empty, 64, 32),
            None
        );
    }

    #[test]
    fn canvas_screen_rect_centers_in_large_panel_and_maps_2x_canvas() {
        // Large preview panel (800x600) offset at (320, 48), with a 128x64 canvas at 2x (256x128).
        let panel_rect =
            egui::Rect::from_min_size(egui::pos2(320.0, 48.0), Vec2::new(800.0, 600.0));
        let display_size = fit_preserving_aspect(
            Vec2::new(128.0 * 2.0, 64.0 * 2.0),
            panel_rect.size() - Vec2::splat(20.0),
        );
        assert_eq!(display_size, Vec2::new(256.0, 128.0));

        let canvas_rect = canvas_screen_rect(panel_rect, display_size);
        assert_eq!(canvas_rect.size(), Vec2::new(256.0, 128.0));
        assert_eq!(canvas_rect.center(), panel_rect.center());
        assert_eq!(canvas_rect.left_top(), egui::pos2(592.0, 284.0));
        assert_eq!(canvas_rect.right_bottom(), egui::pos2(848.0, 412.0));

        // Canvas corners and centre map to exact canvas pixels, not panel fractions.
        assert_eq!(
            map_canvas_mouse(canvas_rect.left_top(), canvas_rect, 128, 64),
            Some((0.0, 0.0))
        );
        assert_eq!(
            map_canvas_mouse(canvas_rect.center(), canvas_rect, 128, 64),
            Some((64.0, 32.0))
        );
        assert_eq!(
            map_canvas_mouse(canvas_rect.right_bottom(), canvas_rect, 128, 64),
            Some((128.0, 64.0))
        );

        // 2x displayed canvas maps at half scale: +20x, +10y screen points -> (10, 5) canvas px.
        assert_eq!(
            map_canvas_mouse(
                canvas_rect.left_top() + Vec2::new(20.0, 10.0),
                canvas_rect,
                128,
                64
            ),
            Some((10.0, 5.0))
        );

        // Pointer inside the panel margin (outside the canvas) clamps to the canvas edge,
        // never mapping through the panel size.
        let top_left_margin = egui::pos2(panel_rect.left() + 40.0, panel_rect.top() + 40.0);
        assert!(panel_rect.contains(top_left_margin));
        assert!(!canvas_rect.contains(top_left_margin));
        assert_eq!(
            map_canvas_mouse(top_left_margin, canvas_rect, 128, 64),
            Some((0.0, 0.0))
        );

        let bottom_right_margin = egui::pos2(panel_rect.right() - 40.0, panel_rect.bottom() - 40.0);
        assert!(panel_rect.contains(bottom_right_margin));
        assert!(!canvas_rect.contains(bottom_right_margin));
        assert_eq!(
            map_canvas_mouse(bottom_right_margin, canvas_rect, 128, 64),
            Some((128.0, 64.0))
        );
    }

    #[test]
    fn canvas_screen_rect_with_fit_preserving_aspect_maps_scaled_down_canvas() {
        // Narrow tall panel (300x500): bounds 280x480 constrain a 128x64 canvas at 4x (512x256)
        // down to 280x140 centered vertically with generous top/bottom panel margins.
        let panel_rect =
            egui::Rect::from_min_size(egui::pos2(100.0, 20.0), Vec2::new(300.0, 500.0));
        let display_size = fit_preserving_aspect(
            Vec2::new(128.0 * 4.0, 64.0 * 4.0),
            panel_rect.size() - Vec2::splat(20.0),
        );
        assert_eq!(display_size, Vec2::new(280.0, 140.0));

        let canvas_rect = canvas_screen_rect(panel_rect, display_size);
        assert_eq!(canvas_rect.left_top(), egui::pos2(110.0, 200.0));
        assert_eq!(canvas_rect.right_bottom(), egui::pos2(390.0, 340.0));

        assert_eq!(
            map_canvas_mouse(canvas_rect.left_top(), canvas_rect, 128, 64),
            Some((0.0, 0.0))
        );
        assert_eq!(
            map_canvas_mouse(canvas_rect.center(), canvas_rect, 128, 64),
            Some((64.0, 32.0))
        );
        assert_eq!(
            map_canvas_mouse(canvas_rect.right_bottom(), canvas_rect, 128, 64),
            Some((128.0, 64.0))
        );
        // Above the canvas inside the panel clamps y to 0 while keeping x mapped inside canvas.
        assert_eq!(
            map_canvas_mouse(
                egui::pos2(canvas_rect.center().x, panel_rect.top() + 5.0),
                canvas_rect,
                128,
                64
            ),
            Some((64.0, 0.0))
        );
    }

    #[test]
    fn live_canvas_paints_and_tracks_mouse_only_inside_canvas_rect() {
        let ctx = egui::Context::default();
        let tex = ctx.load_texture(
            "test-live-canvas",
            ColorImage::new([128, 64], vec![egui::Color32::WHITE; 128 * 64]),
            CANVAS_TEXTURE_OPTIONS,
        );
        let screen_rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(800.0, 600.0));

        let run_frame = |pointer_pos: Option<egui::Pos2>| {
            let mut raw = egui::RawInput {
                screen_rect: Some(screen_rect),
                ..Default::default()
            };
            if let Some(pos) = pointer_pos {
                raw.events.push(egui::Event::PointerMoved(pos));
            }
            let mut preview_out = None;
            let mut full_output = ctx.run_ui(raw, |ui| {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE.inner_margin(Margin::ZERO))
                    .show(ui, |ui| {
                        let available = ui.available_size();
                        preview_out = Some(show_live_canvas(
                            ui,
                            available,
                            tex.id(),
                            (128, 64),
                            2.0,
                            egui::Color32::WHITE,
                        ));
                    });
            });
            full_output.textures_delta.clear();
            (preview_out.unwrap(), full_output)
        };

        // Prime layout on frame 1 so egui knows widget rects before hit-testing.
        let (initial, full_output) = run_frame(None);
        let expected_rect = canvas_screen_rect(screen_rect, Vec2::new(256.0, 128.0));
        assert_eq!(initial.canvas_rect, expected_rect);

        // Verify the painted textured rect is the exact same rect used for mouse mapping.
        let painted_tex_rect = full_output.shapes.iter().find_map(|cs| match &cs.shape {
            egui::Shape::Rect(rect_shape) if rect_shape.fill_texture_id() == tex.id() => {
                Some(rect_shape.rect)
            }
            _ => None,
        });
        assert_eq!(painted_tex_rect, Some(initial.canvas_rect));

        // Pointer in the panel margin (inside panel, outside canvas) is ignored —
        // it must not map through the panel size.
        let margin_pos = egui::pos2(20.0, 20.0);
        assert!(screen_rect.contains(margin_pos));
        assert!(!expected_rect.contains(margin_pos));
        let (margin_out, _) = run_frame(Some(margin_pos));
        assert_eq!(margin_out.mouse_update, None);

        let left_margin_pos = egui::pos2(expected_rect.left() - 5.0, expected_rect.center().y);
        let (left_margin_out, _) = run_frame(Some(left_margin_pos));
        assert_eq!(left_margin_out.mouse_update, None);

        // Top-left pixel of the canvas -> (0, 0).
        let (tl_out, _) = run_frame(Some(expected_rect.left_top()));
        assert_eq!(tl_out.mouse_update, Some((0.0, 0.0, false)));

        // 2x displayed canvas maps at half scale: +20x, +10y -> (10, 5).
        let (scaled_out, _) = run_frame(Some(expected_rect.left_top() + Vec2::new(20.0, 10.0)));
        assert_eq!(scaled_out.mouse_update, Some((10.0, 5.0, false)));

        // Centre of the canvas -> (w/2, h/2).
        let (center_out, _) = run_frame(Some(expected_rect.center()));
        assert_eq!(center_out.mouse_update, Some((64.0, 32.0, false)));

        // Bottom-right corner of the canvas -> (w, h).
        let (br_out, _) = run_frame(Some(expected_rect.right_bottom()));
        assert_eq!(br_out.mouse_update, Some((128.0, 64.0, false)));
    }

    #[test]
    fn trigger_gif_export_opens_preview_without_writing_until_modal_save() {
        let temp = tempfile::tempdir().expect("tempdir");
        let sketch_dir = temp.path().join("sketches");
        fs::create_dir_all(&sketch_dir).expect("sketch dir");
        let sketch_path = sketch_dir.join("preview_only.rs");
        fs::write(&sketch_path, "// dummy\n").expect("write sketch");

        let ctx = egui::Context::default();
        let (dark_wasm, _) = compiled_test_wasms();
        let mut app = new_test_app(temp.path().join("cache"));
        app.document = Some(DocumentSource::UserFile(sketch_path));
        app.export_fps = 15;
        app.export_frames = 4;
        app.active_sketch = Some(
            ActiveSketch::from_wasm(dark_wasm.clone(), sketch_dir.clone(), None).expect("sketch"),
        );

        // Pressing [EXPORT GIF] / Ctrl+E must encode in memory and open the preview modal
        // without opening an OS save dialog or writing any .gif file to disk.
        app.trigger_gif_export(&ctx);
        assert!(app.gif_exporting);

        let deadline = Instant::now() + Duration::from_secs(15);
        while app.gif_exporting && Instant::now() < deadline {
            app.poll_gif_events();
            thread::sleep(Duration::from_millis(10));
        }
        app.poll_gif_events();

        assert!(!app.gif_exporting, "GIF preview export should finish");
        assert!(app.gif_export_error.is_none());
        assert!(app.gif_preview_open, "preview modal must open after export");

        let preview = app.gif_preview.as_ref().expect("gif_preview populated");
        assert_eq!(preview.default_filename, "preview_only.gif");
        assert!(preview.saved_path.is_none());
        assert!(preview.bytes.starts_with(b"GIF89a"));
        assert_eq!(preview.frames.len(), 4);

        let gif_files_before_save: Vec<_> = fs::read_dir(&sketch_dir)
            .expect("read sketch_dir")
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("gif"))
            .collect();
        assert!(
            gif_files_before_save.is_empty(),
            "trigger_gif_export must not write any .gif files before modal save"
        );

        // Rendering the preview modal without clicking [SAVE .GIF] must emit no Save action.
        let mut action = None;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            if let Some(preview) = &mut app.gif_preview {
                action = show_gif_preview_window(
                    ui.ctx(),
                    preview,
                    &mut app.gif_preview_open,
                    true,
                    app.palette,
                );
            }
        });
        out.textures_delta.clear();
        assert_eq!(action, None);

        // Confirming save in the modal writes the preview bytes to the chosen path.
        let out_path = sketch_dir.join("preview_only.gif");
        app.save_gif_preview_to_path(&out_path);
        assert!(app.gif_export_error.is_none());
        assert!(out_path.is_file());
        let saved_bytes = fs::read(&out_path).expect("read saved gif");
        assert_eq!(saved_bytes, app.gif_preview.as_ref().unwrap().bytes);
        assert_eq!(
            app.gif_preview.as_ref().unwrap().saved_path.as_deref(),
            Some(out_path.as_path())
        );

        // Background re-encoding must use kept raw frames (even with active_sketch removed)
        // and save the optimized result.
        app.active_sketch = None;
        let orig_bytes = app.gif_preview.as_ref().unwrap().bytes.clone();
        let orig_w = app.gif_preview.as_ref().unwrap().width;
        let orig_h = app.gif_preview.as_ref().unwrap().height;
        let mut opt = app.gif_preview.as_ref().unwrap().options;
        opt.frame_skip = 2;
        opt.colors = 8;
        opt.frame_diff = true;
        opt.scale = 2;
        app.schedule_gif_optimize(GifPreviewAction::Reencode(opt), &ctx);

        let opt_deadline = Instant::now() + Duration::from_secs(10);
        while app.gif_preview.as_ref().unwrap().reencoding && Instant::now() < opt_deadline {
            app.poll_gif_optimize_events(&ctx);
            thread::sleep(Duration::from_millis(10));
        }
        app.poll_gif_optimize_events(&ctx);

        let optimized = app.gif_preview.as_ref().unwrap();
        assert!(!optimized.reencoding);
        assert_eq!(optimized.frames.len(), 2);
        assert_eq!(optimized.width, orig_w * 2);
        assert_eq!(optimized.height, orig_h * 2);
        assert_ne!(optimized.bytes, orig_bytes);

        let opt_path = sketch_dir.join("preview_optimized.gif");
        app.save_gif_preview_to_path(&opt_path);
        assert_eq!(
            fs::read(&opt_path).expect("read optimized gif"),
            app.gif_preview.as_ref().unwrap().bytes
        );
    }

    fn run_code_pane_frame(
        app: &mut EditorApp,
        ctx: &egui::Context,
        time: f64,
        events: Vec<egui::Event>,
    ) {
        let raw = egui::RawInput {
            time: Some(time),
            focused: true,
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |ui| {
            app.render_code_pane(ui);
        });
        out.textures_delta.clear();
    }

    #[test]
    fn coach_apply_verified_code_supports_single_step_undo_and_redo() {
        let temp = tempfile::tempdir().expect("tempdir");
        let sketch_path = temp.path().join("sketch.rs");
        let original = "fn draw(frame: &mut Frame) {\n    frame.background(0.0);\n}\n";
        let applied =
            "fn draw(frame: &mut Frame) {\n    frame.background(0.2);\n    frame.circle(0.5, 0.5, 0.25);\n}\n";
        fs::write(&sketch_path, original).expect("write sketch");

        let mut app = new_test_app(temp.path().join("cache"));
        app.load_sketch(
            DocumentSource::UserFile(sketch_path.clone()),
            original.to_string(),
            None,
        );
        let ctx = egui::Context::default();

        // Render and focus the code editor first.
        app.request_code_focus = true;
        run_code_pane_frame(&mut app, &ctx, 0.1, Vec::new());
        run_code_pane_frame(&mut app, &ctx, 0.2, Vec::new());

        // Apply Coach verified code.
        app.handle_coach_action(CoachAction::ApplyVerifiedCode(applied.to_string()), &ctx);
        assert_eq!(app.code, applied);
        assert!(app.request_code_focus);
        assert!(!app.dirty);
        assert_eq!(fs::read_to_string(&sketch_path).unwrap(), applied);

        // Settle focus after [APPLY], then undo once -> restores exact original text.
        run_code_pane_frame(&mut app, &ctx, 0.3, Vec::new());
        run_code_pane_frame(
            &mut app,
            &ctx,
            0.4,
            vec![egui::Event::Key {
                key: egui::Key::Z,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::COMMAND,
            }],
        );
        assert_eq!(app.code, original);
        assert!(app.dirty);

        // Redo once -> re-applies the Coach code and matches disk again.
        run_code_pane_frame(
            &mut app,
            &ctx,
            0.5,
            vec![egui::Event::Key {
                key: egui::Key::Z,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
            }],
        );
        assert_eq!(app.code, applied);
        assert!(!app.dirty);
    }

    #[test]
    fn external_reload_on_clean_buffer_supports_single_step_undo_and_redo() {
        let temp = tempfile::tempdir().expect("tempdir");
        let sketch_path = temp.path().join("watched.rs");
        let initial = "fn draw(frame: &mut Frame) { frame.background(0.0); }\n";
        let external = "fn draw(frame: &mut Frame) { frame.background(0.9); }\n";
        fs::write(&sketch_path, initial).expect("write initial");

        let mut app = new_test_app(temp.path().join("cache"));
        app.load_sketch(
            DocumentSource::UserFile(sketch_path.clone()),
            initial.to_string(),
            None,
        );
        let ctx = egui::Context::default();

        // Focus code editor so TextEdit state is initialized.
        app.request_code_focus = true;
        run_code_pane_frame(&mut app, &ctx, 0.1, Vec::new());
        run_code_pane_frame(&mut app, &ctx, 0.2, Vec::new());

        // Deliver external file change while buffer is clean.
        app.watch_tx
            .send(WatchEvent {
                path: sketch_path,
                contents: external.to_string(),
            })
            .expect("send watch event");
        app.poll_watch_events(&ctx);
        assert_eq!(app.code, external);
        assert!(!app.dirty);

        // Single undo reverts the external reload and marks buffer dirty against disk.
        run_code_pane_frame(
            &mut app,
            &ctx,
            0.3,
            vec![egui::Event::Key {
                key: egui::Key::Z,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::COMMAND,
            }],
        );
        assert_eq!(app.code, initial);
        assert!(app.dirty);

        // Redo restores the reloaded disk contents.
        run_code_pane_frame(
            &mut app,
            &ctx,
            0.4,
            vec![egui::Event::Key {
                key: egui::Key::Z,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
            }],
        );
        assert_eq!(app.code, external);
        assert!(!app.dirty);
    }

    #[test]
    fn ai_off_hides_and_disables_cli_agent_engine() {
        let settings = EditorSettings::parse_text(
            "ai=off\nai_opted_in=true\nai_engine=cli\nai_cli_tool=claude\nai_cli_cloud_opted_in=true\n",
        );
        assert!(settings.ai_disabled);
        assert_eq!(settings.ai_engine, Some(CoachEngine::CliAgent));
        assert!(settings.ai_cli_cloud_opted_in);

        let opts = LaunchOptions::default();
        assert!(
            !opts.coach_allowed(&settings),
            "ai=off must disable CLI Agent identically to BuiltIn and External"
        );

        let temp = tempfile::tempdir().expect("tempdir");
        let mut app = new_test_app(temp.path().join("cache"));
        app.coach_allowed = opts.coach_allowed(&settings);
        app.coach.engine = CoachEngine::CliAgent;
        app.coach.opted_in = true;
        app.coach.cli_cloud_opted_in = true;

        let ctx = egui::Context::default();
        app.toggle_coach(&ctx);
        assert!(!app.coach.open);
        assert!(!app.coach.opt_in_dialog_open);
    }

    fn staged(source: &str, builds: bool) -> crate::coach_agent::StagedEdit {
        crate::coach_agent::StagedEdit {
            source: source.to_string(),
            summary: "Lighter background".to_string(),
            check: if builds {
                CandidateCheck::ok()
            } else {
                CandidateCheck::failed("line 2: cannot find value `x` in this scope")
            },
        }
    }

    /// Adds a finished agent edit turn (as `CoachEvent::AgentFinished` would) and returns its id.
    fn push_agent_turn(
        app: &mut EditorApp,
        staged_edit: Option<crate::coach_agent::StagedEdit>,
        base: &str,
    ) -> u64 {
        app.coach.push_turn_with_retry(
            CoachMode::Code,
            "[CODE] lighter".to_string(),
            "lighter".to_string(),
            Vec::new(),
            "lighter".to_string(),
            None,
        );
        let turn = app.coach.active_turn_mut().expect("turn");
        turn.agent = Some(AgentTurnState::default());
        apply_agent_outcome(turn, "I made it lighter.".to_string(), staged_edit, base);
        let id = turn.id;
        app.coach.active_turn_id = None;
        id
    }

    fn agent_resolution(app: &EditorApp, id: u64) -> Option<AgentEditResolution> {
        app.coach
            .current_turns()
            .iter()
            .find(|t| t.id == id)
            .and_then(|t| t.agent.as_ref())
            .and_then(|a| a.resolution)
    }

    #[test]
    fn agent_edit_is_staged_until_apply_and_undoes_in_one_step() {
        let temp = tempfile::tempdir().expect("tempdir");
        let sketch_path = temp.path().join("sketch.rs");
        let original = "fn draw() {\n    background(0);\n}\n";
        let applied = "fn draw() {\n    background(64);\n}\n";
        fs::write(&sketch_path, original).expect("write sketch");
        let mut app = new_test_app(temp.path().join("cache"));
        app.load_sketch(
            DocumentSource::UserFile(sketch_path.clone()),
            original.to_string(),
            None,
        );
        let ctx = egui::Context::default();
        app.request_code_focus = true;
        run_code_pane_frame(&mut app, &ctx, 0.1, Vec::new());
        run_code_pane_frame(&mut app, &ctx, 0.2, Vec::new());

        let id = push_agent_turn(&mut app, Some(staged(applied, true)), original);
        // Finishing the turn shows a diff but never touches the buffer or the file.
        assert_eq!(app.code, original);
        assert_eq!(fs::read_to_string(&sketch_path).unwrap(), original);
        let turn = app
            .coach
            .current_turns()
            .iter()
            .find(|t| t.id == id)
            .unwrap();
        assert!(turn.code_diff.as_ref().is_some_and(|d| !d.hunks.is_empty()));
        assert!(matches!(
            turn.code_verify,
            Some(CodeVerifyResult::Verified { .. })
        ));

        app.handle_coach_action(CoachAction::ApplyAgentEdit(id), &ctx);
        assert_eq!(app.code, applied);
        assert_eq!(fs::read_to_string(&sketch_path).unwrap(), applied);
        assert_eq!(
            agent_resolution(&app, id),
            Some(AgentEditResolution::Applied)
        );

        // One Cmd/Ctrl+Z restores the previous buffer.
        run_code_pane_frame(&mut app, &ctx, 0.3, Vec::new());
        run_code_pane_frame(
            &mut app,
            &ctx,
            0.4,
            vec![egui::Event::Key {
                key: egui::Key::Z,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::COMMAND,
            }],
        );
        assert_eq!(app.code, original);

        // An applied edit cannot be applied a second time.
        app.handle_coach_action(CoachAction::ApplyAgentEdit(id), &ctx);
        assert_eq!(app.code, original);
    }

    #[test]
    fn agent_edit_that_does_not_build_or_is_stale_or_rejected_is_never_applied() {
        let temp = tempfile::tempdir().expect("tempdir");
        let original = "fn draw() {\n    background(0);\n}\n";
        let mut app = new_test_app(temp.path().join("cache"));
        app.code = original.to_string();
        let ctx = egui::Context::default();

        // Compile gate: a failing staged edit shows the compiler message and cannot apply.
        let failing = push_agent_turn(&mut app, Some(staged("BROKEN\n", false)), original);
        let turn = app
            .coach
            .current_turns()
            .iter()
            .find(|t| t.id == failing)
            .unwrap();
        match &turn.code_verify {
            Some(CodeVerifyResult::NoBuildingFix { reason }) => {
                assert!(reason.contains("cannot find value"), "{reason}");
            }
            other => panic!("expected NoBuildingFix, got {other:?}"),
        }
        assert!(agent_edit_applicable_code(turn).is_none());
        app.handle_coach_action(CoachAction::ApplyAgentEdit(failing), &ctx);
        assert_eq!(app.code, original);

        // Stale: the buffer changed after the agent read it.
        let stale = push_agent_turn(&mut app, Some(staged("fn draw() {}\n", true)), original);
        app.code = format!("{original}// edited meanwhile\n");
        app.handle_coach_action(CoachAction::ApplyAgentEdit(stale), &ctx);
        assert!(app.code.ends_with("// edited meanwhile\n"));
        assert_eq!(
            agent_resolution(&app, stale),
            Some(AgentEditResolution::Stale)
        );

        // Reject leaves the buffer alone and disables [APPLY].
        app.code = original.to_string();
        let rejected = push_agent_turn(&mut app, Some(staged("fn draw() {}\n", true)), original);
        app.handle_coach_action(CoachAction::RejectAgentEdit(rejected), &ctx);
        assert_eq!(
            agent_resolution(&app, rejected),
            Some(AgentEditResolution::Rejected)
        );
        app.handle_coach_action(CoachAction::ApplyAgentEdit(rejected), &ctx);
        assert_eq!(app.code, original);

        // No edit proposed: nothing to apply.
        let none = push_agent_turn(&mut app, None, original);
        let turn = app
            .coach
            .current_turns()
            .iter()
            .find(|t| t.id == none)
            .unwrap();
        assert!(turn.code_verify.is_none() && turn.code_diff.is_none());
    }

    #[test]
    fn cancelling_an_agent_turn_discards_the_staged_edit() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut app = new_test_app(temp.path().join("cache"));
        app.code = "fn draw() {}\n".to_string();
        app.coach.push_turn_with_retry(
            CoachMode::Code,
            "[CODE] x".to_string(),
            "x".to_string(),
            Vec::new(),
            "x".to_string(),
            None,
        );
        let flag = Arc::new(AtomicBool::new(false));
        app.coach.cancel_flag = Some(Arc::clone(&flag));
        app.coach.streaming = true;
        let id = {
            let turn = app.coach.active_turn_mut().unwrap();
            turn.agent = Some(AgentTurnState::default());
            turn.id
        };
        app.cancel_active_coach_request();
        assert!(
            flag.load(Ordering::Relaxed),
            "cancel flag reaches the worker"
        );
        let turn = app
            .coach
            .current_turns()
            .iter()
            .find(|t| t.id == id)
            .unwrap();
        assert!(turn.agent.as_ref().unwrap().cancelled);
        assert!(agent_edit_applicable_code(turn).is_none());
    }

    #[test]
    fn agent_toggle_off_keeps_phase_one_routing_and_ai_off_hides_it() {
        let mut state = CoachPaneState {
            engine: CoachEngine::CliAgent,
            ..CoachPaneState::default()
        };
        // Off by default: every mode is the read-only phase-1 path.
        assert!(!state.cli_agent_mode);
        for mode in [
            CoachMode::Hint,
            CoachMode::Explain,
            CoachMode::Code,
            CoachMode::Ask,
        ] {
            assert!(!state.uses_agent_edit(mode));
        }
        // On: only CODE becomes an agent edit; HINT, EXPLAIN and ASK stay chat-only.
        state.cli_agent_mode = true;
        assert!(state.uses_agent_edit(CoachMode::Code));
        for mode in [CoachMode::Hint, CoachMode::Explain, CoachMode::Ask] {
            assert!(!state.uses_agent_edit(mode));
        }
        // Mistral Vibe and non-CLI engines never run agent edits.
        state.cli_tool = crate::settings::CliAgentTool::MistralVibe;
        assert!(!state.uses_agent_edit(CoachMode::Code));
        state.cli_tool = crate::settings::CliAgentTool::Claude;
        state.engine = CoachEngine::External;
        assert!(!state.uses_agent_edit(CoachMode::Code));

        // ai=off: the remembered toggle is loaded but the Coach (and [AGENT]) never shows
        // and nothing is spawned.
        let settings = EditorSettings::parse_text(
            "ai=off\nai_opted_in=true\nai_engine=cli\nai_cli_tool=claude\nai_cli_cloud_opted_in=true\nai_cli_agent_mode=true\n",
        );
        assert!(settings.ai_cli_agent_mode);
        let opts = LaunchOptions::default();
        let temp = tempfile::tempdir().expect("tempdir");
        let mut app = new_test_app(temp.path().join("cache"));
        app.coach_allowed = opts.coach_allowed(&settings);
        assert!(!app.coach_allowed);
        app.coach.engine = CoachEngine::CliAgent;
        app.coach.opted_in = true;
        app.coach.cli_cloud_opted_in = true;
        app.coach.cli_agent_mode = true;
        app.coach.open = true;
        let ctx = egui::Context::default();
        app.submit_coach_request(CoachMode::Code, "fix it".to_string(), None, &ctx);
        assert!(!app.coach.streaming);
        assert!(app.coach.current_turns().is_empty());
    }

    #[test]
    fn cli_agent_submit_refuses_spawn_before_cloud_opt_in() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut app = new_test_app(temp.path().join("cache"));
        app.coach_allowed = true;
        app.coach.open = true;
        app.coach.opted_in = true;
        app.coach.engine = CoachEngine::CliAgent;
        app.coach.cli_cloud_opted_in = false;
        assert!(!app.coach.is_chat_ready());

        let ctx = egui::Context::default();
        app.submit_coach_request(CoachMode::Hint, "help".to_string(), None, &ctx);
        assert!(!app.coach.streaming);
        assert!(app.coach.current_turns().is_empty());
        assert!(app
            .coach
            .server_error
            .as_deref()
            .is_some_and(|e| e.contains("opt-in required")));
    }
}
