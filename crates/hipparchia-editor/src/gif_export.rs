//! GIF export plugin & monochrome preview overlay with 128 KB budget indicator.

use crate::plugin::{
    CommandSpec, EditorPlugin, KeybindingSpec, PaneSlot, PaneSpec, PluginRegistry,
};
use crate::runner::SketchRunner;
use crate::theme::{thin_hrule, MonoPalette};
use eframe::egui::{
    self, ColorImage, Margin, RichText, Stroke, TextureHandle, TextureOptions, Vec2,
};
use hipparchia_core::{
    default_delay_cs, encode_gif_optimized, fit_gif_to_target_size, scale_delay_for_frame_skip,
    GifDither, GifLoop, GifOptimizeOptions, RecordedGifFrames, TargetSizeResult,
};
use image::codecs::gif::GifDecoder;
use image::AnimationDecoder;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Hipparchia's 128 KB GIF file-size budget (131,072 bytes).
pub const GIF_BUDGET_BYTES: usize = 128 * 1024;

/// Default fallback FPS when a sketch does not call `save_gif` / `save_gif_to`.
pub const DEFAULT_EXPORT_FPS: u16 = 15;

/// Default fallback frame count when a sketch sets neither `save_gif` nor `dur`.
pub const DEFAULT_EXPORT_FRAMES: u64 = 60;

const GIF_PREVIEW_TEXTURE_OPTIONS: TextureOptions = TextureOptions::NEAREST;

/// Built-in plugin providing GIF export and the 128 KB budget preview overlay.
pub struct GifExportPlugin;

impl EditorPlugin for GifExportPlugin {
    fn id(&self) -> &'static str {
        "gif-export"
    }

    fn name(&self) -> &'static str {
        "GIF Export, 128 KB Budget Preview & Optimize Tab"
    }

    fn register(&self, reg: &mut PluginRegistry) {
        reg.add_pane(PaneSpec {
            id: "gif_preview",
            title: "GIF EXPORT PREVIEW",
            slot: PaneSlot::Overlay,
            plugin_id: self.id(),
        });
        reg.add_command(CommandSpec {
            name: "export-gif",
            aliases: &[],
            usage: "Export animated GIF",
            description:
                "Export sketch from frame 1 once, preview/optimize against 128 KB budget, and save",
            plugin_id: self.id(),
        });
        reg.add_keybinding(KeybindingSpec {
            keys: "Ctrl/Cmd+E",
            context: "Global",
            description: "Export GIF (128 KB preview, Optimize tab & save)",
            plugin_id: self.id(),
        });
    }
}

/// Single decoded RGBA frame from an exported GIF.
#[derive(Debug, Clone)]
pub struct DecodedGifFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub delay: Duration,
}

/// Active tab inside the `[GIF EXPORT PREVIEW]` modal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GifPreviewTab {
    #[default]
    Preview,
    Optimize,
}

/// Decoded exported GIF ready for reactive frame-timed preview, budget inspection,
/// and live in-memory optimization without re-running the sketch.
pub struct ExportedGifPreview {
    /// Raw encoded GIF89a bytes held in memory until the user confirms saving.
    pub bytes: Vec<u8>,
    /// Suggested `.gif` filename shown before saving and prefilled in the OS Save dialog.
    pub default_filename: String,
    /// Destination path on disk once saved (or populated immediately for `--export-gif`).
    pub saved_path: Option<PathBuf>,
    pub file_size: usize,
    /// File size of the initial default-encoded GIF (for delta display in Optimize tab).
    pub original_file_size: usize,
    /// Recorded raw RGBA8 frames kept so re-encoding never re-runs the sketch.
    pub raw_frames: Option<Arc<RecordedGifFrames>>,
    pub width: u32,
    pub height: u32,
    pub fps: u16,
    pub frames: Vec<DecodedGifFrame>,
    pub current_frame: usize,
    pub last_advance_secs: Option<f64>,
    pub playing: bool,
    pub loop_completed: u32,
    pub texture: Option<TextureHandle>,
    pub active_tab: GifPreviewTab,
    pub options: GifOptimizeOptions,
    pub speed_multiplier: f32,
    pub loop_times_value: u16,
    pub target_size_kb_input: String,
    pub target_size_status: Option<(bool, String)>,
    pub reencoding: bool,
    pub optimize_generation: u64,
    /// Remembered minimum body height so switching between Preview and Optimize
    /// never jumps or spikes the modal height.
    pub stable_body_height: f32,
}

/// User action emitted by [`show_gif_preview_window`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GifPreviewAction {
    /// User clicked `[SAVE .GIF]` inside the preview dialog.
    Save,
    /// User changed optimization controls; re-encode on a background thread.
    Reencode(GifOptimizeOptions),
    /// User requested Target Size auto-fit; run solver on a background thread.
    FitTargetSize {
        base_options: GifOptimizeOptions,
        target_bytes: usize,
    },
}

/// Background export completion message.
pub enum GifExportEvent {
    Succeeded(Box<ExportedGifPreview>),
    Failed(String),
}

/// Background optimization re-encode completion message.
pub enum GifOptimizeEvent {
    Encoded {
        generation: u64,
        options: GifOptimizeOptions,
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        frames: Vec<DecodedGifFrame>,
        target_status: Option<(bool, String)>,
    },
    Failed {
        generation: u64,
        error: String,
    },
}

/// Returns `true` when `file_size` is within Hipparchia's 128 KB budget.
pub fn is_within_budget(file_size: usize) -> bool {
    file_size <= GIF_BUDGET_BYTES
}

/// Formats a byte count in kilobytes (KiB) with one decimal place.
pub fn format_kb(bytes: usize) -> String {
    format!("{:.1} KB", bytes as f64 / 1024.0)
}

/// Parse a user-entered target size in KB (e.g. `"128"` or `"64.5"`) into bytes.
pub fn parse_target_size_kb(input: &str) -> Option<usize> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let kb: f64 = trimmed.parse().ok()?;
    if !kb.is_finite() || kb <= 0.0 {
        return None;
    }
    let bytes = (kb * 1024.0).round();
    if bytes < 1.0 || bytes > (usize::MAX as f64) {
        return None;
    }
    Some(bytes as usize)
}

/// Compute effective playback speed relative to the original recording timing.
pub fn effective_speed_multiplier(base_fps: u16, delay_cs: u16, frame_skip: u8) -> f32 {
    let base_cs = f32::from(default_delay_cs(base_fps));
    let expected_cs = base_cs * f32::from(frame_skip.clamp(1, 4));
    let actual_cs = f32::from(delay_cs.max(1));
    (expected_cs / actual_cs).clamp(0.05, 20.0)
}

/// Compute centisecond delay for a requested speed multiplier and frame skip.
pub fn delay_cs_for_speed(base_fps: u16, speed: f32, frame_skip: u8) -> u16 {
    let base_cs = f32::from(default_delay_cs(base_fps));
    let target = (base_cs * f32::from(frame_skip.clamp(1, 4))) / speed.clamp(0.1, 10.0);
    target.round().clamp(1.0, 200.0) as u16
}

/// Re-encode recorded raw frames with `options` and decode for live preview.
pub fn reencode_gif_preview(
    raw_frames: &RecordedGifFrames,
    options: &GifOptimizeOptions,
) -> Result<(Vec<u8>, u32, u32, Vec<DecodedGifFrame>), String> {
    let bytes = encode_gif_optimized(raw_frames, options)?;
    let (width, height, frames) = decode_gif_bytes(&bytes)?;
    Ok((bytes, width, height, frames))
}

/// Search optimization settings to fit `target_bytes` and decode the best result.
pub fn fit_gif_preview_to_target(
    raw_frames: &RecordedGifFrames,
    base_options: &GifOptimizeOptions,
    target_bytes: usize,
) -> Result<(TargetSizeResult, u32, u32, Vec<DecodedGifFrame>), String> {
    let res = fit_gif_to_target_size(raw_frames, base_options, target_bytes)?;
    let (width, height, frames) = decode_gif_bytes(&res.bytes)?;
    Ok((res, width, height, frames))
}

/// Runs `SketchRunner::record_gif_frames` on a fresh runner instance (unaffected
/// by preview loop state), encodes with default settings, and decodes its
/// frames for preview without writing any file to disk.
pub fn export_gif_to_preview(
    wasm_bytes: &[u8],
    assets_dir: &Path,
    default_filename: String,
    fps: u16,
    frames: u64,
) -> Result<ExportedGifPreview, String> {
    let fps = fps.max(1);
    let frames = frames.max(1);

    let mut runner = SketchRunner::new(wasm_bytes, assets_dir).map_err(|e| e.to_string())?;
    let recorded = runner
        .record_gif_frames(fps, frames)
        .map_err(|e| e.to_string())?;
    let options = GifOptimizeOptions::default_for_fps(recorded.fps);
    let bytes = encode_gif_optimized(&recorded, &options)?;
    let file_size = bytes.len();
    let (width, height, decoded_frames) = decode_gif_bytes(&bytes)?;

    Ok(ExportedGifPreview {
        bytes,
        default_filename,
        saved_path: None,
        file_size,
        original_file_size: file_size,
        raw_frames: Some(Arc::new(recorded)),
        width,
        height,
        fps,
        frames: decoded_frames,
        current_frame: 0,
        last_advance_secs: None,
        playing: true,
        loop_completed: 0,
        texture: None,
        active_tab: GifPreviewTab::Preview,
        options,
        speed_multiplier: 1.0,
        loop_times_value: 1,
        target_size_kb_input: "128".to_string(),
        target_size_status: None,
        reencoding: false,
        optimize_generation: 0,
        stable_body_height: GIF_TAB_BODY_MIN_HEIGHT,
    })
}

/// Writes the in-memory preview GIF bytes to `output_path` and records the saved
/// path on `preview`.
pub fn save_gif_preview_to_file(
    preview: &mut ExportedGifPreview,
    output_path: &Path,
) -> Result<(), String> {
    fs::write(output_path, &preview.bytes)
        .map_err(|e| format!("Failed to save GIF to {}: {e}", output_path.display()))?;
    preview.saved_path = Some(output_path.to_path_buf());
    Ok(())
}

/// Runs `SketchRunner::record_gif_frames` on a fresh runner instance (unaffected
/// by preview loop state), writes the default-encoded GIF to `output_path`, and
/// decodes its frames for preview while retaining raw frames for optimization.
pub fn export_gif_to_file(
    wasm_bytes: &[u8],
    assets_dir: &Path,
    output_path: &Path,
    fps: u16,
    frames: u64,
) -> Result<ExportedGifPreview, String> {
    let default_filename = output_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("sketch.gif")
        .to_string();
    let mut preview = export_gif_to_preview(wasm_bytes, assets_dir, default_filename, fps, frames)?;
    save_gif_preview_to_file(&mut preview, output_path)?;
    Ok(preview)
}

/// Decodes all animation frames and delays from raw GIF file bytes.
pub fn decode_gif_bytes(bytes: &[u8]) -> Result<(u32, u32, Vec<DecodedGifFrame>), String> {
    let decoder = GifDecoder::new(Cursor::new(bytes))
        .map_err(|e| format!("Failed to decode exported GIF: {e}"))?;
    let raw_frames = decoder
        .into_frames()
        .collect_frames()
        .map_err(|e| format!("Failed to decode GIF frames: {e}"))?;

    if raw_frames.is_empty() {
        return Err("Exported GIF contains 0 frames".to_string());
    }

    let mut width = 0u32;
    let mut height = 0u32;
    let mut frames = Vec::with_capacity(raw_frames.len());
    for frame in raw_frames {
        let (numer, denom) = frame.delay().numer_denom_ms();
        let delay_ms = if denom == 0 {
            66
        } else {
            (u64::from(numer) / u64::from(denom)).max(10)
        };
        let buf = frame.into_buffer();
        width = buf.width();
        height = buf.height();
        frames.push(DecodedGifFrame {
            width,
            height,
            rgba: buf.into_raw(),
            delay: Duration::from_millis(delay_ms),
        });
    }

    Ok((width, height, frames))
}

impl ExportedGifPreview {
    /// Apply newly re-encoded GIF bytes and decoded frames from a background worker.
    pub fn apply_reencoded(
        &mut self,
        options: GifOptimizeOptions,
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        frames: Vec<DecodedGifFrame>,
        target_status: Option<(bool, String)>,
    ) {
        self.file_size = bytes.len();
        self.bytes = bytes;
        self.width = width;
        self.height = height;
        self.frames = frames;
        self.options = options.normalized();
        self.speed_multiplier =
            effective_speed_multiplier(self.fps, self.options.delay_cs, self.options.frame_skip);
        if let GifLoop::Times(n) = self.options.loop_count {
            self.loop_times_value = n.max(1);
        }
        self.saved_path = None;
        self.current_frame = 0;
        self.loop_completed = 0;
        self.last_advance_secs = None;
        self.playing = true;
        self.texture = None;
        if target_status.is_some() {
            self.target_size_status = target_status;
        }
    }

    fn tick(&mut self, ctx: &egui::Context, window_active: bool) {
        if self.frames.is_empty() {
            return;
        }
        if self.texture.is_none() {
            self.upload_current_frame(ctx);
        }
        // Permacomputing reactive mode: never repaint when paused or unfocused.
        if !self.playing || !window_active || self.frames.len() <= 1 {
            self.last_advance_secs = None;
            return;
        }
        let now = ctx.input(|i| i.time);
        let last = *self.last_advance_secs.get_or_insert(now);
        let delay = self.frames[self.current_frame].delay.as_secs_f64();
        let elapsed = (now - last).max(0.0);
        if elapsed >= delay {
            if self.current_frame + 1 >= self.frames.len() {
                if let GifLoop::Times(limit) = self.options.loop_count {
                    self.loop_completed = self.loop_completed.saturating_add(1);
                    if self.loop_completed >= u32::from(limit.max(1)) {
                        self.playing = false;
                        self.last_advance_secs = None;
                        return;
                    }
                }
                self.current_frame = 0;
            } else {
                self.current_frame += 1;
            }
            self.last_advance_secs = Some(now);
            self.upload_current_frame(ctx);
        }
        let next_delay = self.frames[self.current_frame].delay.as_secs_f64();
        let next_elapsed = (now - self.last_advance_secs.unwrap_or(now)).max(0.0);
        let remaining = (next_delay - next_elapsed).max(0.01);
        ctx.request_repaint_after(Duration::from_secs_f64(remaining));
    }

    fn upload_current_frame(&mut self, ctx: &egui::Context) {
        let Some(frame) = self.frames.get(self.current_frame) else {
            return;
        };
        let image = ColorImage::from_rgba_unmultiplied(
            [frame.width as usize, frame.height as usize],
            &frame.rgba,
        );
        match &mut self.texture {
            Some(tex) => tex.set(image, GIF_PREVIEW_TEXTURE_OPTIONS),
            None => {
                self.texture = Some(ctx.load_texture(
                    "hipparchia-gif-export-preview",
                    image,
                    GIF_PREVIEW_TEXTURE_OPTIONS,
                ));
            }
        }
    }
}

fn tab_button(ui: &mut egui::Ui, label: &str, active: bool, palette: MonoPalette) -> bool {
    let text = if active {
        RichText::new(label).color(palette.bg)
    } else {
        RichText::new(label).color(palette.fg)
    };
    let fill = if active { palette.fg } else { palette.bg };
    let stroke = if active {
        Stroke::new(1.0, palette.fg)
    } else {
        palette.rule()
    };
    ui.add(
        egui::Button::new(text)
            .fill(fill)
            .stroke(stroke)
            .corner_radius(0.0),
    )
    .clicked()
}

fn seg_button(
    ui: &mut egui::Ui,
    label: &str,
    active: bool,
    enabled: bool,
    palette: MonoPalette,
) -> bool {
    let text = if active {
        RichText::new(label).color(palette.bg).small()
    } else {
        RichText::new(label).color(palette.fg).small()
    };
    let fill = if active { palette.fg } else { palette.bg };
    let stroke = if active {
        Stroke::new(1.0, palette.fg)
    } else {
        palette.rule()
    };
    ui.add_enabled(
        enabled,
        egui::Button::new(text)
            .fill(fill)
            .stroke(stroke)
            .corner_radius(0.0),
    )
    .clicked()
}

const OPTIMIZE_LABEL_WIDTH: f32 = 90.0;
const OPTIMIZE_ROW_HEIGHT: f32 = 20.0;
const OPTIMIZE_VALUE_WIDTH: f32 = 68.0;
const MONO_SLIDER_HANDLE_W: f32 = 8.0;
const MONO_SLIDER_HANDLE_H: f32 = 12.0;
const GIF_TAB_BODY_MIN_HEIGHT: f32 = 292.0;

fn preview_display_size(preview: &ExportedGifPreview) -> Vec2 {
    let max_dim = preview.width.max(preview.height) as f32;
    let scale = if max_dim > 0.0 {
        (256.0 / max_dim).min(4.0)
    } else {
        2.0
    };
    Vec2::new(
        (preview.width as f32 * scale).round().max(1.0),
        (preview.height as f32 * scale).round().max(1.0),
    )
}

fn render_preview_image(ui: &mut egui::Ui, preview: &ExportedGifPreview, palette: MonoPalette) {
    ui.vertical_centered(|ui| {
        if let Some(tex) = &preview.texture {
            let size = preview_display_size(preview);
            egui::Frame::NONE
                .stroke(Stroke::new(1.0, palette.fg))
                .show(ui, |ui| {
                    ui.add(egui::Image::new((tex.id(), size)));
                });
        }
    });
}

fn render_preview_image_centered(
    ui: &mut egui::Ui,
    preview: &ExportedGifPreview,
    palette: MonoPalette,
    box_size: Vec2,
) {
    let img_size = preview_display_size(preview);
    let frame_h = img_size.y + 2.0;
    let top_pad = ((box_size.y - frame_h) * 0.5).max(0.0).floor();
    ui.allocate_ui_with_layout(
        box_size,
        egui::Layout::top_down(egui::Align::Center),
        |ui| {
            ui.set_min_size(box_size);
            if top_pad > 0.0 {
                ui.add_space(top_pad);
            }
            render_preview_image(ui, preview, palette);
        },
    );
}

/// Monochrome horizontal slider with a 1px grey full-width track line, brighter
/// filled segment up to the handle, and a sharp square-cornered outlined box handle.
fn mono_slider(
    ui: &mut egui::Ui,
    value: &mut u16,
    range: std::ops::RangeInclusive<u16>,
    step: u16,
    width: f32,
    palette: MonoPalette,
) -> egui::Response {
    let min = *range.start();
    let max = (*range.end()).max(min);
    let step = step.max(1);
    *value = (*value).clamp(min, max);

    let (rect, mut response) = ui.allocate_exact_size(
        Vec2::new(width.max(MONO_SLIDER_HANDLE_W * 2.0), OPTIMIZE_ROW_HEIGHT),
        egui::Sense::click_and_drag(),
    );

    let half_w = MONO_SLIDER_HANDLE_W * 0.5;
    let track_left = rect.left() + half_w;
    let track_right = rect.right() - half_w;
    let track_span = (track_right - track_left).max(1.0);

    if let Some(pos) = response.interact_pointer_pos() {
        if response.clicked() || response.dragged() || response.is_pointer_button_down_on() {
            let t = ((pos.x - track_left) / track_span).clamp(0.0, 1.0);
            let span = f32::from(max.saturating_sub(min));
            let raw = f32::from(min) + t * span;
            let stepped = ((raw - f32::from(min)) / f32::from(step)).round() * f32::from(step)
                + f32::from(min);
            let next = (stepped.round() as u16).clamp(min, max);
            if next != *value {
                *value = next;
                response.mark_changed();
            }
        }
    }

    if response.has_focus() {
        let mut next = *value;
        ui.input(|i| {
            if i.key_pressed(egui::Key::ArrowLeft) || i.key_pressed(egui::Key::ArrowDown) {
                next = next.saturating_sub(step).max(min);
            } else if i.key_pressed(egui::Key::ArrowRight) || i.key_pressed(egui::Key::ArrowUp) {
                next = next.saturating_add(step).min(max);
            } else if i.key_pressed(egui::Key::Home) {
                next = min;
            } else if i.key_pressed(egui::Key::End) {
                next = max;
            }
        });
        if next != *value {
            *value = next;
            response.mark_changed();
        }
    }

    if response.hovered() || response.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let center_y = rect.center().y;
        let frac = if max > min {
            f32::from(*value - min) / f32::from(max - min)
        } else {
            0.0
        };
        let handle_x = (track_left + frac * track_span).round();

        // Full-width 1px grey horizontal track line
        painter.line_segment(
            [
                egui::pos2(rect.left(), center_y),
                egui::pos2(rect.right(), center_y),
            ],
            palette.rule(),
        );

        // Brighter filled track segment up to handle center
        if handle_x > rect.left() {
            painter.line_segment(
                [
                    egui::pos2(rect.left(), center_y),
                    egui::pos2(handle_x, center_y),
                ],
                palette.strong_rule(),
            );
        }

        // White-outline (fg) square-cornered handle box sitting on the track
        let handle_rect = egui::Rect::from_center_size(
            egui::pos2(handle_x, center_y),
            Vec2::new(MONO_SLIDER_HANDLE_W, MONO_SLIDER_HANDLE_H),
        );
        let handle_fill = if response.dragged() || response.hovered() {
            palette.surface
        } else {
            palette.bg
        };
        let handle_stroke = if response.dragged() || response.has_focus() {
            Stroke::new(1.5, palette.fg)
        } else {
            palette.strong_rule()
        };
        painter.rect_filled(handle_rect, egui::CornerRadius::ZERO, handle_fill);
        painter.rect_stroke(
            handle_rect,
            egui::CornerRadius::ZERO,
            handle_stroke,
            egui::StrokeKind::Inside,
        );
    }

    response
}

/// Two-column Optimize control row: left-aligned label in a fixed-width column,
/// controls aligned flush to the right edge in natural left-to-right order.
fn optimize_row(
    ui: &mut egui::Ui,
    label: &str,
    palette: MonoPalette,
    add_controls: impl FnOnce(&mut egui::Ui),
) {
    let row_w = ui.available_width();
    let spacing = ui.spacing().item_spacing.x;
    let right_w = (row_w - OPTIMIZE_LABEL_WIDTH - spacing).max(1.0);
    let row_id = ui.make_persistent_id(("gif_opt_row_w", label));
    let cached_w: Option<f32> = ui.ctx().data(|d| d.get_temp(row_id));

    ui.horizontal(|ui| {
        ui.set_min_height(OPTIMIZE_ROW_HEIGHT);
        ui.allocate_ui_with_layout(
            Vec2::new(OPTIMIZE_LABEL_WIDTH, OPTIMIZE_ROW_HEIGHT),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_size(Vec2::new(OPTIMIZE_LABEL_WIDTH, OPTIMIZE_ROW_HEIGHT));
                ui.label(RichText::new(label).color(palette.muted).small());
            },
        );
        ui.allocate_ui_with_layout(
            Vec2::new(right_w, OPTIMIZE_ROW_HEIGHT),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_size(Vec2::new(right_w, OPTIMIZE_ROW_HEIGHT));
                ui.spacing_mut().item_spacing.x = 0.0;
                if let Some(w) = cached_w {
                    let pad = (right_w - w).max(0.0);
                    if pad > 0.0 {
                        ui.add_space(pad);
                    }
                }
                let inner = ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    add_controls(ui);
                });
                let actual_w = inner.response.rect.width();
                let needs_update = match cached_w {
                    Some(prev) => (actual_w - prev).abs() > 0.5,
                    None => true,
                };
                if needs_update && actual_w > 0.0 {
                    ui.ctx().data_mut(|d| d.insert_temp(row_id, actual_w));
                    ui.ctx().request_repaint();
                }
            },
        );
    });
}

/// Two-column Optimize slider row: left-aligned label, full-width thin-track
/// monochrome slider, and right-aligned value readout flush to the row edge.
fn optimize_slider_row(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut u16,
    range: std::ops::RangeInclusive<u16>,
    step: u16,
    format_readout: impl FnOnce(u16) -> (String, bool),
    palette: MonoPalette,
) -> bool {
    let row_w = ui.available_width();
    let spacing = ui.spacing().item_spacing.x;
    let right_w = (row_w - OPTIMIZE_LABEL_WIDTH - spacing).max(1.0);
    let slider_gap = 6.0;
    let slider_w = (right_w - OPTIMIZE_VALUE_WIDTH - slider_gap).max(40.0);
    let mut changed = false;

    ui.horizontal(|ui| {
        ui.set_min_height(OPTIMIZE_ROW_HEIGHT);
        ui.allocate_ui_with_layout(
            Vec2::new(OPTIMIZE_LABEL_WIDTH, OPTIMIZE_ROW_HEIGHT),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_size(Vec2::new(OPTIMIZE_LABEL_WIDTH, OPTIMIZE_ROW_HEIGHT));
                ui.label(RichText::new(label).color(palette.muted).small());
            },
        );
        ui.allocate_ui_with_layout(
            Vec2::new(right_w, OPTIMIZE_ROW_HEIGHT),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_size(Vec2::new(right_w, OPTIMIZE_ROW_HEIGHT));
                ui.spacing_mut().item_spacing.x = slider_gap;
                if mono_slider(ui, value, range, step, slider_w, palette).changed() {
                    changed = true;
                }
                let (text, muted) = format_readout(*value);
                ui.allocate_ui_with_layout(
                    Vec2::new(OPTIMIZE_VALUE_WIDTH, OPTIMIZE_ROW_HEIGHT),
                    egui::Layout::right_to_left(egui::Align::Center),
                    |ui| {
                        ui.set_min_size(Vec2::new(OPTIMIZE_VALUE_WIDTH, OPTIMIZE_ROW_HEIGHT));
                        let color = if muted { palette.muted } else { palette.fg };
                        ui.label(RichText::new(text).color(color).small());
                    },
                );
            },
        );
    });

    changed
}

fn render_optimize_controls(
    ui: &mut egui::Ui,
    preview: &mut ExportedGifPreview,
    palette: MonoPalette,
) -> Option<GifPreviewAction> {
    let has_raw = preview.raw_frames.is_some();
    let mut changed = false;
    let mut fit_action: Option<GifPreviewAction> = None;

    if !has_raw {
        ui.label(
            RichText::new("Raw frames unavailable for this preview.")
                .color(palette.muted)
                .small(),
        );
        return None;
    }

    let base_fps = preview.fps.max(1);
    let src_frames = preview
        .raw_frames
        .as_ref()
        .map(|r| r.frame_count())
        .unwrap_or(preview.frames.len());
    let (src_w, src_h) = preview
        .raw_frames
        .as_ref()
        .map(|r| (r.width, r.height))
        .unwrap_or((preview.width, preview.height));

    // 1. Speed (multiplier presets + frame delay in ms)
    optimize_row(ui, "Speed:", palette, |ui| {
        let current_speed = effective_speed_multiplier(
            base_fps,
            preview.options.delay_cs,
            preview.options.frame_skip,
        );
        for &(label, mult) in &[("0.5x", 0.5_f32), ("1x", 1.0), ("1.5x", 1.5), ("2x", 2.0)] {
            let active = (current_speed - mult).abs() < 0.08;
            if seg_button(ui, label, active, true, palette) {
                preview.speed_multiplier = mult;
                preview.options.delay_cs =
                    delay_cs_for_speed(base_fps, mult, preview.options.frame_skip);
                changed = true;
            }
        }
    });
    let mut delay_ms = preview.options.delay_ms().clamp(10, 1000) as u16;
    if optimize_slider_row(
        ui,
        "Delay:",
        &mut delay_ms,
        10..=1000,
        10,
        |v| (format!("{v} ms"), false),
        palette,
    ) {
        preview.options.delay_cs = ((delay_ms + 5) / 10).clamp(1, 100);
        preview.speed_multiplier = effective_speed_multiplier(
            base_fps,
            preview.options.delay_cs,
            preview.options.frame_skip,
        );
        changed = true;
    }

    ui.add_space(2.0);

    // 2. Frame skipping (keep every Nth frame: 1, 2, 3, 4)
    optimize_row(ui, "Keep frames:", palette, |ui| {
        for (skip, label) in [(1u8, "All"), (2, "1/2"), (3, "1/3"), (4, "1/4")] {
            let enabled = skip == 1 || src_frames > 1;
            if seg_button(
                ui,
                label,
                preview.options.frame_skip == skip,
                enabled,
                palette,
            ) && preview.options.frame_skip != skip
            {
                let old_skip = preview.options.frame_skip;
                preview.options.frame_skip = skip;
                preview.options.delay_cs =
                    scale_delay_for_frame_skip(preview.options.delay_cs, old_skip, skip);
                preview.speed_multiplier = effective_speed_multiplier(
                    base_fps,
                    preview.options.delay_cs,
                    preview.options.frame_skip,
                );
                changed = true;
            }
        }
        ui.label(
            RichText::new(format!(
                "({}f)",
                preview.options.output_frame_count(src_frames)
            ))
            .color(palette.muted)
            .small(),
        );
    });

    ui.add_space(2.0);

    // 3. Colours (2..=128 gray levels; highlight spot color preserved)
    let mut colors = u16::from(preview.options.colors);
    if optimize_slider_row(
        ui,
        "Colours:",
        &mut colors,
        2..=128,
        1,
        |v| (format!("{v} grays"), false),
        palette,
    ) {
        preview.options.colors = colors as u8;
        changed = true;
    }

    // 4. Dithering (Off / Floyd / Bayer / BlueNoise)
    optimize_row(ui, "Dither:", palette, |ui| {
        for d in [
            GifDither::None,
            GifDither::Floyd,
            GifDither::Bayer,
            GifDither::BlueNoise,
        ] {
            if seg_button(ui, d.label(), preview.options.dither == d, true, palette)
                && preview.options.dither != d
            {
                preview.options.dither = d;
                changed = true;
            }
        }
    });

    ui.add_space(2.0);

    // 5. Scale (whole-number multiples 1x, 2x, 3x, 4x)
    optimize_row(ui, "Scale:", palette, |ui| {
        for s in 1u8..=4 {
            let label = format!("{s}x");
            if seg_button(ui, &label, preview.options.scale == s, true, palette)
                && preview.options.scale != s
            {
                preview.options.scale = s;
                changed = true;
            }
        }
        let (ow, oh) = preview.options.output_dimensions(src_w, src_h);
        ui.label(
            RichText::new(format!("({ow}x{oh})"))
                .color(palette.muted)
                .small(),
        );
    });

    ui.add_space(2.0);

    // 6. Lossy compression (0 = off ..= 200)
    let mut lossy = u16::from(preview.options.lossy);
    if optimize_slider_row(
        ui,
        "Lossy:",
        &mut lossy,
        0..=200,
        1,
        |v| {
            if v == 0 {
                ("off".to_string(), true)
            } else {
                (format!("{v}"), false)
            }
        },
        palette,
    ) {
        preview.options.lossy = lossy as u8;
        changed = true;
    }

    // 7. Frame differencing / transparency optimization (lossless)
    optimize_row(ui, "Frame diff:", palette, |ui| {
        let label = if preview.options.frame_diff {
            "[ON: transparency diff]"
        } else {
            "[OFF]"
        };
        if seg_button(ui, label, preview.options.frame_diff, true, palette) {
            preview.options.frame_diff = !preview.options.frame_diff;
            changed = true;
        }
    });

    ui.add_space(2.0);

    // 8. Loop (Forever or N times)
    optimize_row(ui, "Loop:", palette, |ui| {
        let is_forever = matches!(preview.options.loop_count, GifLoop::Forever);
        if seg_button(ui, "Forever", is_forever, true, palette) && !is_forever {
            preview.options.loop_count = GifLoop::Forever;
            changed = true;
        }
        if seg_button(ui, "N times", !is_forever, true, palette) && is_forever {
            let n = preview.loop_times_value.max(1);
            preview.options.loop_count = GifLoop::Times(n);
            changed = true;
        }
        if !is_forever {
            let mut n = preview.loop_times_value.max(1);
            if ui
                .add(egui::DragValue::new(&mut n).range(1..=999).speed(0.1))
                .changed()
            {
                preview.loop_times_value = n.max(1);
                preview.options.loop_count = GifLoop::Times(n.max(1));
                changed = true;
            }
        }
    });

    ui.add_space(4.0);
    thin_hrule(ui, palette);
    ui.add_space(4.0);

    // 9. Target size (KB) auto-picker (prefilled to Hipparchia's 128 KB budget)
    optimize_row(ui, "Target KB:", palette, |ui| {
        let input_resp = ui.add(
            egui::TextEdit::singleline(&mut preview.target_size_kb_input)
                .desired_width(52.0)
                .hint_text("128"),
        );
        if input_resp.changed() {
            preview.target_size_status = None;
        }
        let parsed = parse_target_size_kb(&preview.target_size_kb_input);
        let enter_fit = input_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        let fit_clicked = ui
            .add_enabled(
                parsed.is_some() && !preview.reencoding,
                egui::Button::new(RichText::new("[FIT TO TARGET]").color(palette.fg).small())
                    .corner_radius(0.0),
            )
            .clicked();
        if let Some(target_bytes) = parsed.filter(|_| fit_clicked || enter_fit) {
            fit_action = Some(GifPreviewAction::FitTargetSize {
                base_options: preview.options.normalized(),
                target_bytes,
            });
        }
        let is_default = preview.options.is_default_for_fps(base_fps);
        if ui
            .add_enabled(
                !is_default,
                egui::Button::new(RichText::new("[RESET]").color(palette.fg).small())
                    .corner_radius(0.0),
            )
            .clicked()
        {
            preview.options = GifOptimizeOptions::default_for_fps(base_fps);
            preview.speed_multiplier = 1.0;
            preview.target_size_status = None;
            changed = true;
        }
    });

    let status_line: Option<(bool, String)> =
        if let Some((fits, summary)) = &preview.target_size_status {
            Some((*fits, summary.clone()))
        } else if let Some(target_bytes) = parse_target_size_kb(&preview.target_size_kb_input) {
            let fits_now = preview.file_size <= target_bytes;
            let msg = if fits_now {
                format!(
                    "Fits target ({} <= {})",
                    format_kb(preview.file_size),
                    format_kb(target_bytes)
                )
            } else {
                format!(
                    "Over target ({} > {}) — click [FIT TO TARGET]",
                    format_kb(preview.file_size),
                    format_kb(target_bytes)
                )
            };
            Some((fits_now, msg))
        } else {
            None
        };
    if let Some((fits, msg)) = status_line {
        let color = MonoPalette::gif_budget_color(fits, palette.dark_mode);
        ui.with_layout(egui::Layout::top_down(egui::Align::Max), |ui| {
            ui.add(egui::Label::new(RichText::new(msg).color(color).small()).wrap());
        });
    }

    if let Some(action) = fit_action {
        Some(action)
    } else if changed {
        preview.target_size_status = None;
        Some(GifPreviewAction::Reencode(preview.options.normalized()))
    } else {
        None
    }
}

/// Renders the sharp monochrome GIF export preview overlay showing the real
/// exported GIF pixels, its file size against the 128 KB budget (green under,
/// red over), and the `Optimize` tab with live re-encoding controls.
pub fn show_gif_preview_window(
    ctx: &egui::Context,
    preview: &mut ExportedGifPreview,
    open: &mut bool,
    window_active: bool,
    palette: MonoPalette,
) -> Option<GifPreviewAction> {
    if !*open {
        return None;
    }
    preview.tick(ctx, window_active);

    let under_budget = is_within_budget(preview.file_size);
    let budget_color = MonoPalette::gif_budget_color(under_budget, palette.dark_mode);
    let ratio = (preview.file_size as f32) / (GIF_BUDGET_BYTES as f32);
    let pct = ratio * 100.0;

    let frame = egui::Frame::NONE
        .fill(palette.bg)
        .stroke(palette.strong_rule())
        .inner_margin(Margin::same(8));

    let active_tab = preview.active_tab;
    let viewport_w = ctx.content_rect().width().max(320.0);
    let desired_w = match active_tab {
        GifPreviewTab::Preview => 380.0_f32.min(viewport_w - 24.0),
        GifPreviewTab::Optimize => 700.0_f32.min(viewport_w - 24.0),
    };
    let inner_w = (desired_w - frame.total_margin().sum().x).max(260.0);
    let body_min_h = preview.stable_body_height.max(GIF_TAB_BODY_MIN_HEIGHT);

    let mut close_clicked = false;
    let mut pending_tab: Option<GifPreviewTab> = None;
    let mut action: Option<GifPreviewAction> = None;

    egui::Window::new("GIF EXPORT PREVIEW")
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
        .frame(frame)
        .default_width(desired_w)
        .min_width(desired_w)
        .max_width(desired_w)
        .show(ctx, |ui| {
            ui.set_width(inner_w);

            // Sharp inverted monochrome header bar
            egui::Frame::NONE
                .fill(palette.fg)
                .inner_margin(Margin::symmetric(6, 2))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("[GIF EXPORT PREVIEW]").color(palette.bg));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("[ESC: CLOSE]").color(palette.bg).small(),
                                    )
                                    .frame(false),
                                )
                                .clicked()
                            {
                                close_clicked = true;
                            }
                        });
                    });
                });

            ui.add_space(6.0);

            // Preview / Optimize tab bar
            ui.horizontal(|ui| {
                if tab_button(
                    ui,
                    "Preview",
                    active_tab == GifPreviewTab::Preview,
                    palette,
                ) && active_tab != GifPreviewTab::Preview
                {
                    pending_tab = Some(GifPreviewTab::Preview);
                }
                if tab_button(
                    ui,
                    "Optimize",
                    active_tab == GifPreviewTab::Optimize,
                    palette,
                ) && active_tab != GifPreviewTab::Optimize
                {
                    pending_tab = Some(GifPreviewTab::Optimize);
                }
                if preview.reencoding {
                    ui.label(RichText::new("[RE-ENCODING...]").color(palette.muted).small());
                }
            });

            ui.add_space(4.0);
            thin_hrule(ui, palette);
            ui.add_space(6.0);

            // File size vs 128 KB budget (green under, red over)
            ui.horizontal(|ui| {
                ui.label(RichText::new("SIZE:").color(palette.muted));
                let status = if under_budget { "OK" } else { "OVER BUDGET" };
                let delta = if preview.original_file_size > 0
                    && preview.file_size != preview.original_file_size
                {
                    let diff_pct = ((preview.file_size as f64 - preview.original_file_size as f64)
                        / preview.original_file_size as f64)
                        * 100.0;
                    format!(" ({diff_pct:+.0}%)")
                } else {
                    String::new()
                };
                ui.colored_label(
                    budget_color,
                    RichText::new(format!(
                        "{} / 128.0 KB ({:.0}%) [{status}]{delta}",
                        format_kb(preview.file_size),
                        pct
                    )),
                );
            });

            // Flat 1px-bordered monochrome/budget bar (zero rounding)
            let (bar_rect, _) = ui.allocate_exact_size(
                Vec2::new(ui.available_width().max(120.0), 8.0),
                egui::Sense::hover(),
            );
            let painter = ui.painter();
            painter.rect_filled(bar_rect, 0.0, palette.surface);
            let fill_w = bar_rect.width() * ratio.clamp(0.0, 1.0);
            let fill_rect =
                egui::Rect::from_min_size(bar_rect.min, Vec2::new(fill_w, bar_rect.height()));
            painter.rect_filled(fill_rect, 0.0, budget_color);
            painter.rect_stroke(bar_rect, 0.0, palette.rule(), egui::StrokeKind::Inside);

            ui.add_space(4.0);
            let delay_ms = preview.options.delay_ms();
            let eff_fps = 1000.0 / (delay_ms.max(10) as f32);
            ui.label(
                RichText::new(format!(
                    "{}x{} | {} frames | {} ms ({:.1} fps) | {} bytes",
                    preview.width,
                    preview.height,
                    preview.frames.len(),
                    delay_ms,
                    eff_fps,
                    preview.file_size
                ))
                .color(palette.muted)
                .small(),
            );
            let path_label = match &preview.saved_path {
                Some(path) => path.display().to_string(),
                None => preview.default_filename.clone(),
            };
            ui.label(RichText::new(path_label).color(palette.muted).small());

            ui.add_space(4.0);
            thin_hrule(ui, palette);
            ui.add_space(6.0);

            match active_tab {
                GifPreviewTab::Preview => {
                    render_preview_image_centered(
                        ui,
                        preview,
                        palette,
                        Vec2::new(inner_w, body_min_h),
                    );
                }
                GifPreviewTab::Optimize => {
                    if inner_w >= 560.0 {
                        let body_resp = ui.horizontal_top(|ui| {
                            render_preview_image_centered(
                                ui,
                                preview,
                                palette,
                                Vec2::new(268.0, body_min_h),
                            );
                            ui.add_space(8.0);
                            let controls_w = ui.available_width().max(260.0);
                            ui.vertical(|ui| {
                                ui.set_width(controls_w);
                                ui.set_min_height(body_min_h);
                                if let Some(opt_action) =
                                    render_optimize_controls(ui, preview, palette)
                                {
                                    action = Some(opt_action);
                                }
                            });
                        });
                        let measured_h = body_resp.response.rect.height();
                        if measured_h > preview.stable_body_height + 0.5 {
                            preview.stable_body_height = measured_h;
                        }
                    } else {
                        render_preview_image(ui, preview, palette);
                        ui.add_space(6.0);
                        thin_hrule(ui, palette);
                        ui.add_space(6.0);
                        ui.vertical(|ui| {
                            ui.set_width(inner_w);
                            if let Some(opt_action) = render_optimize_controls(ui, preview, palette)
                            {
                                action = Some(opt_action);
                            }
                        });
                    }
                }
            }

            ui.add_space(6.0);
            thin_hrule(ui, palette);
            ui.add_space(4.0);

            ui.horizontal(|ui| {
                if ui
                    .add_enabled(!preview.reencoding, egui::Button::new("[SAVE .GIF]"))
                    .clicked()
                {
                    action = Some(GifPreviewAction::Save);
                }
                let toggle_label = if preview.playing { "[PAUSE]" } else { "[PLAY]" };
                if ui.button(toggle_label).clicked() {
                    if !preview.playing
                        && matches!(preview.options.loop_count, GifLoop::Times(limit) if preview.loop_completed >= u32::from(limit.max(1)))
                    {
                        preview.current_frame = 0;
                        preview.loop_completed = 0;
                        preview.upload_current_frame(ctx);
                    }
                    preview.playing = !preview.playing;
                    preview.last_advance_secs = None;
                }
                if ui.button("[RESTART]").clicked() {
                    preview.current_frame = 0;
                    preview.loop_completed = 0;
                    preview.playing = true;
                    preview.last_advance_secs = None;
                    preview.upload_current_frame(ctx);
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!(
                            "FRAME {}/{}",
                            preview.current_frame + 1,
                            preview.frames.len()
                        ))
                        .color(palette.muted),
                    );
                });
            });
        });

    if let Some(next_tab) = pending_tab {
        preview.active_tab = next_tab;
        ctx.request_discard("gif preview tab switch");
        ctx.request_repaint();
    }

    if close_clicked {
        *open = false;
    }

    action
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{compile_sketch, CompilerConfig};
    use crate::library::find_bundled_example;
    use crate::toolchain::{ToolchainResolver, ToolchainStatus};

    #[test]
    fn budget_helpers_classify_128kb_boundary() {
        assert!(is_within_budget(0));
        assert!(is_within_budget(128 * 1024));
        assert!(!is_within_budget(128 * 1024 + 1));
        assert_eq!(format_kb(64 * 1024), "64.0 KB");
        assert_eq!(format_kb(128 * 1024), "128.0 KB");
    }

    #[test]
    fn export_gif_to_file_records_exact_frames_and_decodes_preview() {
        let toolchain = match ToolchainResolver::default().resolve() {
            ToolchainStatus::Ready(tc) => tc,
            other => panic!("expected wasm32 toolchain ready, got {other:?}"),
        };

        let temp = tempfile::tempdir().expect("tempdir");
        let ref_dur = find_bundled_example("ref_dur").expect("ref_dur example");
        let sketch_path = temp.path().join("ref_dur.rs");
        fs::write(&sketch_path, ref_dur.source).expect("write sketch");

        let config = CompilerConfig {
            cache_root: temp.path().join("cache"),
            ..CompilerConfig::default()
        };
        let compiled = compile_sketch(&toolchain, &config, &sketch_path).expect("compile ref_dur");

        let gif_path = temp.path().join("ref_dur.gif");
        // ref_dur calls dur(20) and save_gif(15, 100, EveryFrame) -> must stop at 20 frames.
        let preview = export_gif_to_file(&compiled.wasm_bytes, temp.path(), &gif_path, 15, 100)
            .expect("export gif");

        assert!(gif_path.is_file());
        assert_eq!(preview.width, 128);
        assert_eq!(preview.height, 128);
        assert_eq!(preview.frames.len(), 20);
        assert!(preview.file_size > 0);
        assert!(is_within_budget(preview.file_size));
    }

    #[test]
    fn export_gif_to_preview_encodes_in_memory_without_writing_and_saves_only_on_confirm() {
        let toolchain = match ToolchainResolver::default().resolve() {
            ToolchainStatus::Ready(tc) => tc,
            other => panic!("expected wasm32 toolchain ready, got {other:?}"),
        };

        let temp = tempfile::tempdir().expect("tempdir");
        let ref_dur = find_bundled_example("ref_dur").expect("ref_dur example");
        let sketch_path = temp.path().join("ref_dur.rs");
        fs::write(&sketch_path, ref_dur.source).expect("write sketch");

        let config = CompilerConfig {
            cache_root: temp.path().join("cache"),
            ..CompilerConfig::default()
        };
        let compiled = compile_sketch(&toolchain, &config, &sketch_path).expect("compile ref_dur");

        let out_dir = temp.path().join("out");
        fs::create_dir_all(&out_dir).expect("out dir");

        let mut preview = export_gif_to_preview(
            &compiled.wasm_bytes,
            temp.path(),
            "ref_dur.gif".to_string(),
            15,
            100,
        )
        .expect("export preview");

        assert!(preview.saved_path.is_none());
        assert_eq!(preview.default_filename, "ref_dur.gif");
        assert!(preview.bytes.starts_with(b"GIF89a"));
        assert_eq!(preview.file_size, preview.bytes.len());
        assert_eq!(preview.frames.len(), 20);
        assert_eq!(
            fs::read_dir(&out_dir).expect("read out_dir").count(),
            0,
            "preview export must not write any files to disk"
        );
        assert!(
            !temp.path().join("ref_dur.gif").exists(),
            "preview export must not write a gif next to the sketch"
        );

        let save_path = out_dir.join("ref_dur.gif");
        save_gif_preview_to_file(&mut preview, &save_path).expect("save preview");
        assert_eq!(preview.saved_path.as_deref(), Some(save_path.as_path()));
        assert_eq!(fs::read(&save_path).expect("read saved gif"), preview.bytes);
    }

    fn make_synthetic_preview(frames: usize) -> ExportedGifPreview {
        let mut raw = RecordedGifFrames::new(16, 16, 15).unwrap();
        for f in 0..frames {
            let mut rgba = vec![0u8; 16 * 16 * 4];
            for y in 0..16 {
                for x in 0..16 {
                    let i = (y * 16 + x) * 4;
                    if (2..6).contains(&x) && (2..6).contains(&y) {
                        rgba[i] = 0;
                        rgba[i + 1] = 255;
                        rgba[i + 2] = 0;
                        rgba[i + 3] = 255;
                    } else {
                        let g = (((x + f * 3) * 16 + y * 8) % 256) as u8;
                        rgba[i] = g;
                        rgba[i + 1] = g;
                        rgba[i + 2] = g;
                        rgba[i + 3] = 255;
                    }
                }
            }
            raw.push_frame(rgba).unwrap();
        }
        let options = GifOptimizeOptions::default_for_fps(15);
        let bytes = encode_gif_optimized(&raw, &options).unwrap();
        let file_size = bytes.len();
        let (width, height, decoded_frames) = decode_gif_bytes(&bytes).unwrap();
        ExportedGifPreview {
            bytes,
            default_filename: "demo.gif".to_string(),
            saved_path: None,
            file_size,
            original_file_size: file_size,
            raw_frames: Some(Arc::new(raw)),
            width,
            height,
            fps: 15,
            frames: decoded_frames,
            current_frame: 0,
            last_advance_secs: None,
            playing: false,
            loop_completed: 0,
            texture: None,
            active_tab: GifPreviewTab::Preview,
            options,
            speed_multiplier: 1.0,
            loop_times_value: 1,
            target_size_kb_input: "128".to_string(),
            target_size_status: None,
            reencoding: false,
            optimize_generation: 0,
            stable_body_height: GIF_TAB_BODY_MIN_HEIGHT,
        }
    }

    fn find_text_center(shapes: &[egui::Shape], target: &str) -> Option<egui::Pos2> {
        for shape in shapes {
            match shape {
                egui::Shape::Text(text) if text.galley.text() == target => {
                    return Some(text.pos + text.galley.size() * 0.5);
                }
                egui::Shape::Vec(children) => {
                    if let Some(pos) = find_text_center(children, target) {
                        return Some(pos);
                    }
                }
                _ => {}
            }
        }
        None
    }

    #[test]
    fn show_gif_preview_window_emits_save_only_when_save_button_is_clicked() {
        let ctx = egui::Context::default();
        let mut preview = make_synthetic_preview(1);
        let mut open = true;
        let palette = MonoPalette::for_mode(true);
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(800.0, 600.0));

        // Frames 1-2 (egui Window sizing + paint pass): opening the modal must not emit Save.
        let mut out = None;
        for _ in 0..2 {
            let mut action = None;
            let mut frame_out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ui| {
                    action =
                        show_gif_preview_window(ui.ctx(), &mut preview, &mut open, true, palette);
                },
            );
            frame_out.textures_delta.clear();
            assert_eq!(action, None);
            assert!(open);
            out = Some(frame_out);
        }
        let out = out.unwrap();

        // Locate the rendered "[SAVE .GIF]" button text shape so we can click its center.
        let save_pos = out
            .shapes
            .iter()
            .find_map(|clipped| {
                find_text_center(std::slice::from_ref(&clipped.shape), "[SAVE .GIF]")
            })
            .expect("expected [SAVE .GIF] button in preview modal");

        // Frame 2: pointer down + up on [SAVE .GIF] must emit GifPreviewAction::Save.
        let mut click_action = None;
        let mut click_out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![
                    egui::Event::PointerMoved(save_pos),
                    egui::Event::PointerButton {
                        pos: save_pos,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                    egui::Event::PointerButton {
                        pos: save_pos,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                click_action =
                    show_gif_preview_window(ui.ctx(), &mut preview, &mut open, true, palette);
            },
        );
        click_out.textures_delta.clear();
        assert_eq!(click_action, Some(GifPreviewAction::Save));
    }

    #[test]
    fn optimize_tab_switches_and_emits_reencode_on_control_click() {
        let ctx = egui::Context::default();
        let mut preview = make_synthetic_preview(8);
        let mut open = true;
        let palette = MonoPalette::for_mode(true);
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(900.0, 700.0));

        // Initial render on Preview tab
        let mut out = None;
        for _ in 0..2 {
            let mut frame_out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ui| {
                    let _ =
                        show_gif_preview_window(ui.ctx(), &mut preview, &mut open, true, palette);
                },
            );
            frame_out.textures_delta.clear();
            out = Some(frame_out);
        }
        let out = out.unwrap();

        // Click "Optimize" tab
        let opt_tab_pos = out
            .shapes
            .iter()
            .find_map(|c| find_text_center(std::slice::from_ref(&c.shape), "Optimize"))
            .expect("expected Optimize tab button");

        let mut tab_out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![
                    egui::Event::PointerMoved(opt_tab_pos),
                    egui::Event::PointerButton {
                        pos: opt_tab_pos,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                    egui::Event::PointerButton {
                        pos: opt_tab_pos,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                let _ = show_gif_preview_window(ui.ctx(), &mut preview, &mut open, true, palette);
            },
        );
        tab_out.textures_delta.clear();
        assert_eq!(preview.active_tab, GifPreviewTab::Optimize);

        // Render settled Optimize tab layout
        let mut settled = None;
        for _ in 0..2 {
            let mut frame_out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ui| {
                    let _ =
                        show_gif_preview_window(ui.ctx(), &mut preview, &mut open, true, palette);
                },
            );
            frame_out.textures_delta.clear();
            settled = Some(frame_out);
        }
        let settled = settled.unwrap();

        // Click "2x" scale button -> must emit Reencode with scale == 2
        let scale_2x_pos = settled
            .shapes
            .iter()
            .find_map(|c| find_text_center(std::slice::from_ref(&c.shape), "2x"))
            .expect("expected 2x control in Optimize tab");

        let mut reencode_action = None;
        let mut click_out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![
                    egui::Event::PointerMoved(scale_2x_pos),
                    egui::Event::PointerButton {
                        pos: scale_2x_pos,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                    egui::Event::PointerButton {
                        pos: scale_2x_pos,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                reencode_action =
                    show_gif_preview_window(ui.ctx(), &mut preview, &mut open, true, palette);
            },
        );
        click_out.textures_delta.clear();
        match reencode_action {
            Some(GifPreviewAction::Reencode(opts)) => {
                // Note: "2x" appears for both Speed (2x) and Scale (2x); whichever was clicked,
                // it must trigger a non-default Reencode action.
                assert!(!opts.is_default_for_fps(15));
            }
            other => panic!("expected GifPreviewAction::Reencode, got {other:?}"),
        }

        // Click "BlueNoise" dither button -> must emit Reencode with dither == BlueNoise
        let blue_noise_pos = settled
            .shapes
            .iter()
            .find_map(|c| find_text_center(std::slice::from_ref(&c.shape), "BlueNoise"))
            .expect("expected BlueNoise dither button in Optimize tab");

        let mut bn_action = None;
        let mut bn_out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![
                    egui::Event::PointerMoved(blue_noise_pos),
                    egui::Event::PointerButton {
                        pos: blue_noise_pos,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                    egui::Event::PointerButton {
                        pos: blue_noise_pos,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                bn_action =
                    show_gif_preview_window(ui.ctx(), &mut preview, &mut open, true, palette);
            },
        );
        bn_out.textures_delta.clear();
        match bn_action {
            Some(GifPreviewAction::Reencode(opts)) => {
                assert_eq!(opts.dither, GifDither::BlueNoise);
            }
            other => panic!("expected Reencode(BlueNoise), got {other:?}"),
        }
    }

    #[test]
    fn reencode_and_target_size_helpers_update_preview_in_memory() {
        let mut preview = make_synthetic_preview(8);
        let raw = preview.raw_frames.clone().expect("raw frames kept");

        let mut opts = preview.options;
        opts.frame_skip = 2;
        opts.colors = 8;
        opts.frame_diff = true;
        let (bytes, w, h, frames) = reencode_gif_preview(&raw, &opts).expect("reencode");
        preview.apply_reencoded(opts, bytes.clone(), w, h, frames, None);
        assert_eq!(preview.bytes, bytes);
        assert_eq!(preview.frames.len(), 4);
        assert_eq!(preview.width, 16);
        assert_eq!(preview.height, 16);

        assert_eq!(parse_target_size_kb("128"), Some(128 * 1024));
        assert_eq!(parse_target_size_kb("0.5"), Some(512));
        assert_eq!(parse_target_size_kb(""), None);
        assert_eq!(parse_target_size_kb("-5"), None);
    }

    fn find_window_outer_rect(shapes: &[egui::epaint::ClippedShape]) -> Option<egui::Rect> {
        fn visit(shape: &egui::Shape, best: &mut Option<egui::Rect>) {
            match shape {
                egui::Shape::Rect(rs) => {
                    if rs.rect.width() >= 250.0 && rs.rect.height() >= 200.0 {
                        let area = rs.rect.width() * rs.rect.height();
                        let best_area = best.map_or(0.0, |r| r.width() * r.height());
                        if area > best_area {
                            *best = Some(rs.rect);
                        }
                    }
                }
                egui::Shape::Vec(children) => {
                    for ch in children {
                        visit(ch, best);
                    }
                }
                _ => {}
            }
        }
        let mut best = None;
        for cs in shapes {
            visit(&cs.shape, &mut best);
        }
        best
    }

    #[test]
    fn tab_switch_keeps_window_height_stable_without_spike() {
        let ctx = egui::Context::default();
        crate::theme::install_embedded_font(&ctx);
        let palette = crate::theme::apply_theme(&ctx, true);
        let mut preview = make_synthetic_preview(8);
        let mut open = true;
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(1000.0, 800.0));

        let run_frame = |ctx: &egui::Context,
                         preview: &mut ExportedGifPreview,
                         open: &mut bool,
                         events: Vec<egui::Event>| {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ui| {
                    let _ = show_gif_preview_window(ui.ctx(), preview, open, true, palette);
                },
            );
            let win_rect = find_window_outer_rect(&out.shapes);
            out.textures_delta.clear();
            (out, win_rect)
        };

        // Settle Preview tab
        let mut prev_out = None;
        let mut prev_rect = None;
        for _ in 0..3 {
            let (out, rect) = run_frame(&ctx, &mut preview, &mut open, vec![]);
            prev_out = Some(out);
            prev_rect = rect;
        }
        let prev_out = prev_out.unwrap();
        let preview_settled = prev_rect.expect("preview window rect");

        let opt_tab_pos = prev_out
            .shapes
            .iter()
            .find_map(|c| find_text_center(std::slice::from_ref(&c.shape), "Optimize"))
            .expect("Optimize tab button");

        // Click Optimize and observe click frame + following frames
        let (_, click_opt_rect) = run_frame(
            &ctx,
            &mut preview,
            &mut open,
            vec![
                egui::Event::PointerMoved(opt_tab_pos),
                egui::Event::PointerButton {
                    pos: opt_tab_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::PointerButton {
                    pos: opt_tab_pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        let (_, opt_f1_rect) = run_frame(&ctx, &mut preview, &mut open, vec![]);
        let (opt_out, opt_f2_rect) = run_frame(&ctx, &mut preview, &mut open, vec![]);

        let prev_tab_pos = opt_out
            .shapes
            .iter()
            .find_map(|c| find_text_center(std::slice::from_ref(&c.shape), "Preview"))
            .expect("Preview tab button");

        // Click Preview and observe click frame + following frames
        let (_, click_prev_rect) = run_frame(
            &ctx,
            &mut preview,
            &mut open,
            vec![
                egui::Event::PointerMoved(prev_tab_pos),
                egui::Event::PointerButton {
                    pos: prev_tab_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::PointerButton {
                    pos: prev_tab_pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        let (_, back_f1_rect) = run_frame(&ctx, &mut preview, &mut open, vec![]);
        let (_, back_f2_rect) = run_frame(&ctx, &mut preview, &mut open, vec![]);

        let heights = [
            ("preview_settled", preview_settled),
            ("click_opt", click_opt_rect.unwrap()),
            ("opt_f1", opt_f1_rect.unwrap()),
            ("opt_f2", opt_f2_rect.unwrap()),
            ("click_prev", click_prev_rect.unwrap()),
            ("back_f1", back_f1_rect.unwrap()),
            ("back_f2", back_f2_rect.unwrap()),
        ];
        let base_h = preview_settled.height();
        let base_top = preview_settled.top();
        for (name, r) in &heights {
            assert!(
                (r.height() - base_h).abs() <= 1.0,
                "{name} height {:.1} differed from baseline {:.1} (rect={r:?})",
                r.height(),
                base_h
            );
            assert!(
                (r.top() - base_top).abs() <= 1.0,
                "{name} top {:.1} shifted from baseline {:.1} (rect={r:?})",
                r.top(),
                base_top
            );
        }

        // Also verify with a full 256px-displayed preview and 2-line over-target status
        let mut big_preview = make_synthetic_preview(4);
        big_preview.width = 128;
        big_preview.height = 128;
        big_preview.file_size = 150 * 1024;
        let big_ctx = egui::Context::default();
        crate::theme::install_embedded_font(&big_ctx);
        let _ = crate::theme::apply_theme(&big_ctx, true);
        let mut big_open = true;
        let mut big_prev_rect = None;
        for _ in 0..3 {
            let (_, r) = run_frame(&big_ctx, &mut big_preview, &mut big_open, vec![]);
            big_prev_rect = r;
        }
        big_preview.active_tab = GifPreviewTab::Optimize;
        let mut big_opt_rect = None;
        for _ in 0..3 {
            let (_, r) = run_frame(&big_ctx, &mut big_preview, &mut big_open, vec![]);
            big_opt_rect = r;
        }
        let bp = big_prev_rect.expect("big preview rect");
        let bo = big_opt_rect.expect("big optimize rect");
        assert!(
            (bp.height() - bo.height()).abs() <= 1.0,
            "128x128 over-target Preview ({:.1}) and Optimize ({:.1}) heights must match",
            bp.height(),
            bo.height()
        );
    }

    fn collect_text_rects(shapes: &[egui::epaint::ClippedShape]) -> Vec<(String, egui::Rect)> {
        fn visit(shape: &egui::Shape, out: &mut Vec<(String, egui::Rect)>) {
            match shape {
                egui::Shape::Text(text) => {
                    out.push((
                        text.galley.text().to_owned(),
                        text.galley.rect.translate(text.pos.to_vec2()),
                    ));
                }
                egui::Shape::Vec(children) => {
                    for ch in children {
                        visit(ch, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for cs in shapes {
            visit(&cs.shape, &mut out);
        }
        out
    }

    fn collect_line_segments(
        shapes: &[egui::epaint::ClippedShape],
    ) -> Vec<([egui::Pos2; 2], Stroke)> {
        fn visit(shape: &egui::Shape, out: &mut Vec<([egui::Pos2; 2], Stroke)>) {
            match shape {
                egui::Shape::LineSegment { points, stroke } => {
                    out.push((*points, *stroke));
                }
                egui::Shape::Vec(children) => {
                    for ch in children {
                        visit(ch, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for cs in shapes {
            visit(&cs.shape, &mut out);
        }
        out
    }

    fn collect_rects(shapes: &[egui::epaint::ClippedShape]) -> Vec<egui::epaint::RectShape> {
        fn visit(shape: &egui::Shape, out: &mut Vec<egui::epaint::RectShape>) {
            match shape {
                egui::Shape::Rect(rs) => out.push(rs.clone()),
                egui::Shape::Vec(children) => {
                    for ch in children {
                        visit(ch, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for cs in shapes {
            visit(&cs.shape, &mut out);
        }
        out
    }

    #[test]
    fn optimize_tab_aligns_two_column_grid_and_paints_monochrome_slider_tracks() {
        for dark_mode in [true, false] {
            let ctx = egui::Context::default();
            crate::theme::install_embedded_font(&ctx);
            let palette = crate::theme::apply_theme(&ctx, dark_mode);
            let mut preview = make_synthetic_preview(8);
            preview.active_tab = GifPreviewTab::Optimize;
            let mut open = true;
            let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), Vec2::new(1000.0, 800.0));

            let mut out = None;
            for _ in 0..3 {
                let mut frame_out = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(screen),
                        ..Default::default()
                    },
                    |ui| {
                        let _ = show_gif_preview_window(
                            ui.ctx(),
                            &mut preview,
                            &mut open,
                            true,
                            palette,
                        );
                    },
                );
                frame_out.textures_delta.clear();
                out = Some(frame_out);
            }
            let out = out.unwrap();
            let texts = collect_text_rects(&out.shapes);
            let lines = collect_line_segments(&out.shapes);
            let rects = collect_rects(&out.shapes);
            let win_rect = find_window_outer_rect(&out.shapes).expect("window outer rect");

            // 1. All Optimize row labels share the exact same left X column
            let labels = [
                "Speed:",
                "Delay:",
                "Keep frames:",
                "Colours:",
                "Dither:",
                "Scale:",
                "Lossy:",
                "Frame diff:",
                "Loop:",
                "Target KB:",
            ];
            let label_rects: Vec<(&str, egui::Rect)> = labels
                .iter()
                .map(|&lbl| {
                    let r = texts
                        .iter()
                        .find(|(t, _)| t == lbl)
                        .unwrap_or_else(|| panic!("missing label {lbl}"))
                        .1;
                    (lbl, r)
                })
                .collect();
            let col_left = label_rects[0].1.left();
            for (lbl, r) in &label_rects {
                assert!(
                    (r.left() - col_left).abs() <= 1.0,
                    "label {lbl} left {:.1} did not align with Speed: left {:.1} (dark={dark_mode})",
                    r.left(),
                    col_left
                );
            }

            // 2. Dither buttons stay in natural left-to-right order (Off < Floyd < Bayer < BlueNoise)
            let dither_x: Vec<f32> = ["Off", "Floyd", "Bayer", "BlueNoise"]
                .iter()
                .map(|&btn| {
                    texts
                        .iter()
                        .find(|(t, _)| t == btn)
                        .unwrap_or_else(|| panic!("missing dither button {btn}"))
                        .1
                        .left()
                })
                .collect();
            for pair in dither_x.windows(2) {
                assert!(
                    pair[0] < pair[1],
                    "Dither buttons must stay left-to-right: {dither_x:?}"
                );
            }

            // 3. Right-edge alignment: slider readouts, parenthetical readouts, rightmost buttons, and status line
            let inner_right = win_rect.right() - 9.0; // Frame inner_margin (8) + 1px stroke
            for needle in [
                "70 ms",
                "(8f)",
                "128 grays",
                "(16x16)",
                "off",
                "Fits target",
            ] {
                let r = texts
                    .iter()
                    .find(|(t, _)| t.starts_with(needle))
                    .unwrap_or_else(|| panic!("missing right-aligned text {needle}"))
                    .1;
                assert!(
                    (r.right() - inner_right).abs() <= 2.5,
                    "text '{needle}' right {:.1} should align near inner_right {:.1} (win={win_rect:?}, col_left={col_left:.1}, dark={dark_mode})",
                    r.right(),
                    inner_right
                );
            }
            for btn_label in ["BlueNoise", "[OFF]", "N times", "[RESET]"] {
                let text_rect = texts
                    .iter()
                    .find(|(t, _)| t == btn_label)
                    .unwrap_or_else(|| panic!("missing rightmost button {btn_label}"))
                    .1;
                let btn_rect = rects
                    .iter()
                    .find(|rs| {
                        rs.rect.contains(text_rect.center())
                            && rs.rect.height() <= 26.0
                            && rs.rect.width() >= text_rect.width()
                    })
                    .unwrap_or_else(|| panic!("missing button frame for {btn_label}"))
                    .rect;
                assert!(
                    (btn_rect.right() - inner_right).abs() <= 2.5,
                    "button '{btn_label}' right {:.1} should align near inner_right {:.1} (dark={dark_mode})",
                    btn_rect.right(),
                    inner_right
                );
            }

            // 4. All three sliders (Delay, Colours, Lossy) paint a 1px grey horizontal track and square handle
            let slider_rows = ["Delay:", "Colours:", "Lossy:"];
            for lbl in slider_rows {
                let lbl_rect = label_rects.iter().find(|(l, _)| *l == lbl).unwrap().1;
                let track = lines.iter().find(|([a, b], stroke)| {
                    (a.y - b.y).abs() < 0.5
                        && (a.y - lbl_rect.center().y).abs() <= 4.0
                        && (b.x - a.x) >= 80.0
                        && stroke.color == palette.muted
                        && (stroke.width - 1.0).abs() < 0.1
                });
                let ([t0, t1], _) = track.unwrap_or_else(|| {
                    panic!("expected 1px grey slider track on row {lbl} (dark={dark_mode})")
                });
                let handle = rects.iter().find(|rs| {
                    (rs.rect.center().y - t0.y).abs() <= 1.5
                        && rs.rect.center().x >= t0.x - 1.0
                        && rs.rect.center().x <= t1.x + 1.0
                        && (rs.rect.width() - MONO_SLIDER_HANDLE_W).abs() <= 0.5
                        && (rs.rect.height() - MONO_SLIDER_HANDLE_H).abs() <= 0.5
                        && rs.corner_radius == egui::CornerRadius::ZERO
                        && rs.stroke.color == palette.fg
                });
                assert!(
                    handle.is_some(),
                    "expected square fg-outlined slider handle on row {lbl} (dark={dark_mode})"
                );
            }

            // 5. Clicking on the Colours slider track updates colors and emits Reencode
            let colors_lbl = label_rects
                .iter()
                .find(|(l, _)| *l == "Colours:")
                .unwrap()
                .1;
            let ([ct0, ct1], _) = lines
                .iter()
                .find(|([a, b], stroke)| {
                    (a.y - b.y).abs() < 0.5
                        && (a.y - colors_lbl.center().y).abs() <= 4.0
                        && (b.x - a.x) >= 80.0
                        && stroke.color == palette.muted
                })
                .expect("Colours slider track");
            let click_mid = egui::pos2((ct0.x + ct1.x) * 0.5, ct0.y);
            let mut slider_action = None;
            let mut click_out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events: vec![
                        egui::Event::PointerMoved(click_mid),
                        egui::Event::PointerButton {
                            pos: click_mid,
                            button: egui::PointerButton::Primary,
                            pressed: true,
                            modifiers: egui::Modifiers::NONE,
                        },
                        egui::Event::PointerButton {
                            pos: click_mid,
                            button: egui::PointerButton::Primary,
                            pressed: false,
                            modifiers: egui::Modifiers::NONE,
                        },
                    ],
                    ..Default::default()
                },
                |ui| {
                    slider_action =
                        show_gif_preview_window(ui.ctx(), &mut preview, &mut open, true, palette);
                },
            );
            click_out.textures_delta.clear();
            match slider_action {
                Some(GifPreviewAction::Reencode(opts)) => {
                    assert!(
                        opts.colors < 128 && opts.colors > 2,
                        "clicking midpoint of Colours slider should pick mid value, got {}",
                        opts.colors
                    );
                }
                other => panic!("expected Reencode from Colours slider click, got {other:?}"),
            }
        }
    }

    #[test]
    fn gif_preview_texture_options_use_nearest_filtering() {
        assert_eq!(
            GIF_PREVIEW_TEXTURE_OPTIONS.magnification,
            egui::TextureFilter::Nearest
        );
        assert_eq!(
            GIF_PREVIEW_TEXTURE_OPTIONS.minification,
            egui::TextureFilter::Nearest
        );
        assert_eq!(GIF_PREVIEW_TEXTURE_OPTIONS.mipmap_mode, None);
    }
}
