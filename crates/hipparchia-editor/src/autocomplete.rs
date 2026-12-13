//! Non-AI static API + WGSL autocomplete, doc lookup, and live `naga` WGSL
//! shader validation for the Hipparchia Editor.
//!
//! Pure `egui` + `hipparchia-core` — zero extra dependencies, headless-testable.

use crate::completion_catalogue::{
    CompletionKind, StaticCompletion, RUST_ITEMS, RUST_METHOD_ITEMS, RUST_PATH_ITEMS, WGSL_ITEMS,
    WGSL_UNIFORMS,
};
use crate::diagnostics::{CompilerDiagnostic, DiagnosticSeverity};
use crate::plugin::{CommandSpec, EditorPlugin, KeybindingSpec, PluginRegistry};
use crate::theme::{thin_hrule, MonoPalette, FONT_SIZE, SMALL_FONT_SIZE};
use eframe::egui::{self, Margin, Order, Pos2, Rect, RichText, ScrollArea, Sense, Vec2};
use hipparchia_core::{
    validate_compute_wgsl_with_textures, validate_render_wgsl_with_buffers, validate_wgsl,
    BufferElementKind, Texture, UniformValue,
};
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

const MAX_COMPLETION_ITEMS: usize = 40;
const VISIBLE_POPUP_ROWS: usize = 8;
const WGSL_DEBOUNCE: Duration = Duration::from_millis(250);

/// Built-in plugin providing static Rust + WGSL autocomplete, doc lookup, and
/// live WGSL shader validation.
pub struct AutocompletePlugin;

impl EditorPlugin for AutocompletePlugin {
    fn id(&self) -> &'static str {
        "autocomplete"
    }

    fn name(&self) -> &'static str {
        "Autocomplete & Live WGSL Check"
    }

    fn register(&self, reg: &mut PluginRegistry) {
        reg.add_command(CommandSpec {
            name: "autocomplete",
            aliases: &["complete"],
            usage: "Trigger autocomplete popup",
            description: "Open the Rust / WGSL completion popup at the cursor",
            plugin_id: self.id(),
        });
        reg.add_command(CommandSpec {
            name: "doc-lookup",
            aliases: &["hover"],
            usage: "Show symbol documentation",
            description: "Show signature and reference docs for the symbol at the cursor",
            plugin_id: self.id(),
        });
        reg.add_keybinding(KeybindingSpec {
            keys: "Ctrl+Space",
            context: "Code",
            description: "Trigger autocomplete popup (Up/Down, Tab/Enter, Esc)",
            plugin_id: self.id(),
        });
        reg.add_keybinding(KeybindingSpec {
            keys: "F2",
            context: "Code",
            description: "Show documentation for symbol at cursor",
            plugin_id: self.id(),
        });
    }
}

/// A single completion or documentation item displayed in the popup / hover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionItem {
    pub label: String,
    pub insert: String,
    pub kind: CompletionKind,
    pub signature: String,
    pub doc: String,
    pub details: String,
    pub category: String,
}

impl CompletionItem {
    pub fn from_static(s: &StaticCompletion) -> Self {
        Self {
            label: s.label.to_string(),
            insert: s.insert.to_string(),
            kind: s.kind,
            signature: s.signature.to_string(),
            doc: s.doc.to_string(),
            details: if s.details.is_empty() {
                s.doc.to_string()
            } else {
                s.details.to_string()
            },
            category: s.category.to_string(),
        }
    }
}

/// Which Hipparchia shader constructor owns a [`WgslShaderBlock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WgslShaderKind {
    Pixel,
    Render,
    Compute,
}

/// Extracted `PixelShader::new(...)`, `RenderShader::new(...)`, or
/// `ComputeShader::new(...)` WGSL block inside a Rust sketch file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgslShaderBlock {
    /// Shader kind (`Pixel`, `Render`, or `Compute`).
    pub kind: WgslShaderKind,
    /// Byte offset where the WGSL string content begins (immediately after opening `"`).
    pub content_start: usize,
    /// Byte offset where the WGSL string content ends (at closing `"`).
    pub content_end: usize,
    /// 1-based line in the Rust file where `content_start` lives.
    pub start_line: usize,
    /// 1-based char column in the Rust file where `content_start` lives.
    pub start_col: usize,
    /// 1-based line of `PixelShader::new` / `RenderShader::new` / `ComputeShader::new`.
    pub call_line: usize,
    /// 1-based char column of `PixelShader::new` / `RenderShader::new` / `ComputeShader::new`.
    pub call_col: usize,
    /// Whether this block came from a raw string (`r#*"..."#*`).
    pub is_raw: bool,
    /// WGSL source text passed to `naga`.
    pub wgsl_source: String,
    /// Custom uniforms declared on this shader: `(name, wgsl_type)` where
    /// `wgsl_type` is `"f32"`, `"vec2f"`, `"vec3f"`, `"vec4f"`, `"mat2x2f"`,
    /// `"mat3x3f"`, `"mat4x4f"`, or `"texture_2d<f32>"`.
    pub uniforms: Vec<(String, String)>,
    /// Storage buffers declared with `.buffer(...)` / `.buffer_read(...)`:
    /// `(name, wgsl_elem_type, writable)`.
    pub buffers: Vec<(String, String, bool)>,
    /// Textures declared with `ComputeShader::texture(...)` / `.texture_read(...)`:
    /// `(name, writable)`.
    pub textures: Vec<(String, bool)>,
}

/// Field declared on a user `struct`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructFieldInfo {
    pub name: String,
    pub ty: String,
    pub receiver_kind: Option<String>,
}

/// User-defined `struct` scanned from the current buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructInfo {
    pub name: String,
    pub fields: Vec<StructFieldInfo>,
}

/// Local variable or parameter scanned from the current buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalBindingInfo {
    pub name: String,
    pub ty: String,
    pub receiver_kind: Option<String>,
}

/// User-defined function scanned from the current buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserFnInfo {
    pub name: String,
    pub signature: String,
    pub owner: Option<String>,
}

/// User-defined enum scanned from the current buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserEnumInfo {
    pub name: String,
    pub variants: Vec<String>,
}

/// Byte range of an `impl` block targeting a struct type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImplSpan {
    pub target_struct: String,
    pub start: usize,
    pub end: usize,
}

/// Lightweight single-pass scan of the active Rust sketch buffer.
#[derive(Debug, Clone, Default)]
pub struct BufferScan {
    pub wgsl_blocks: Vec<WgslShaderBlock>,
    pub rust_non_code_ranges: Vec<(usize, usize)>,
    pub structs: Vec<StructInfo>,
    pub impl_spans: Vec<ImplSpan>,
    pub thing_structs: HashSet<String>,
    pub enums: Vec<UserEnumInfo>,
    pub fns: Vec<UserFnInfo>,
    pub locals: Vec<LocalBindingInfo>,
    /// Inferred WGSL element type (`"f32"`, `"vec4f"`, etc.) for `Buffer` bindings,
    /// keyed by `"self.<field>"`, `"<field>"`, or `"<local>"`.
    pub buffer_elem_types: HashMap<String, String>,
}

/// Completion query result anchored to `[replace_start_char..replace_end_char]`.
#[derive(Debug, Clone)]
pub struct CompletionQuery {
    pub replace_start_char: usize,
    pub replace_end_char: usize,
    pub prefix: String,
    pub items: Vec<CompletionItem>,
}

/// Headless-testable state machine for the editor autocomplete and `F2` doc popup.
#[derive(Debug, Clone, Default)]
pub struct AutocompleteState {
    pub open: bool,
    pub items: Vec<CompletionItem>,
    pub selected: usize,
    pub replace_start_char: usize,
    pub replace_end_char: usize,
    pub manual: bool,
    pub doc_popup: Option<(CompletionItem, usize)>,
    pub last_cursor_char: Option<usize>,
}

impl AutocompleteState {
    pub fn is_open(&self) -> bool {
        self.open && !self.items.is_empty()
    }

    pub fn close(&mut self) {
        self.open = false;
        self.items.clear();
        self.selected = 0;
        self.manual = false;
    }

    pub fn close_doc_popup(&mut self) {
        self.doc_popup = None;
    }

    pub fn select_next(&mut self) {
        if !self.items.is_empty() {
            self.selected = (self.selected + 1) % self.items.len();
        }
    }

    pub fn select_prev(&mut self) {
        if !self.items.is_empty() {
            self.selected = (self.selected + self.items.len() - 1) % self.items.len();
        }
    }

    /// Re-query completions after a text edit at `cursor_char`.
    pub fn update_on_edit(&mut self, code: &str, cursor_char: usize) {
        self.doc_popup = None;
        self.last_cursor_char = Some(cursor_char);
        match query_completions(code, cursor_char, false) {
            Some(q) if !q.items.is_empty() => {
                // Avoid annoying popup when the user finished typing an exact single match
                if q.items.len() == 1 && q.items[0].label == q.prefix && !q.prefix.is_empty() {
                    self.close();
                    return;
                }
                self.open = true;
                self.items = q.items;
                self.selected = self.selected.min(self.items.len().saturating_sub(1));
                self.replace_start_char = q.replace_start_char;
                self.replace_end_char = q.replace_end_char;
                self.manual = false;
            }
            _ => self.close(),
        }
    }

    /// Manually trigger completion (`Ctrl+Space`) at `cursor_char`.
    pub fn trigger_manual(&mut self, code: &str, cursor_char: usize) {
        self.doc_popup = None;
        self.last_cursor_char = Some(cursor_char);
        match query_completions(code, cursor_char, true) {
            Some(q) if !q.items.is_empty() => {
                self.open = true;
                self.items = q.items;
                self.selected = 0;
                self.replace_start_char = q.replace_start_char;
                self.replace_end_char = q.replace_end_char;
                self.manual = true;
            }
            _ => self.close(),
        }
    }

    /// Close popup if the user moved the cursor without editing text.
    pub fn sync_cursor_moved(&mut self, cursor_char: usize) {
        if self.last_cursor_char != Some(cursor_char) {
            self.last_cursor_char = Some(cursor_char);
            if self.open {
                self.close();
            }
            if self.doc_popup.is_some() {
                self.doc_popup = None;
            }
        }
    }

    /// Toggle the `F2` documentation popup for the symbol under `cursor_char`.
    pub fn toggle_doc_popup(&mut self, code: &str, cursor_char: usize) {
        self.close();
        if self.doc_popup.is_some() {
            self.doc_popup = None;
            return;
        }
        if let Some(item) = lookup_doc_at_cursor(code, cursor_char) {
            self.doc_popup = Some((item, cursor_char));
            self.last_cursor_char = Some(cursor_char);
        }
    }

    /// Accept the currently selected item (or `index_override`), splicing its
    /// `insert` text into `code` and returning the new cursor char offset.
    pub fn accept(&mut self, code: &mut String, index_override: Option<usize>) -> Option<usize> {
        if !self.is_open() {
            return None;
        }
        let idx = index_override
            .unwrap_or(self.selected)
            .min(self.items.len() - 1);
        let item = self.items[idx].clone();
        let start_byte = char_to_byte_index(code, self.replace_start_char);
        let end_byte = char_to_byte_index(code, self.replace_end_char);
        if start_byte > end_byte || end_byte > code.len() {
            self.close();
            return None;
        }

        // Preserve leading indentation when expanding a multi-line snippet (e.g. `shade`).
        let insert_text = if item.insert.contains('\n') {
            let line_start = code[..start_byte].rfind('\n').map_or(0, |p| p + 1);
            let indent: String = code[line_start..start_byte]
                .chars()
                .take_while(|c| *c == ' ' || *c == '\t')
                .collect();
            if indent.is_empty() {
                item.insert.clone()
            } else {
                item.insert.replace('\n', &format!("\n{indent}"))
            }
        } else {
            item.insert.clone()
        };

        code.replace_range(start_byte..end_byte, &insert_text);
        let new_cursor_char = self.replace_start_char + insert_text.chars().count();
        self.close();
        self.last_cursor_char = Some(new_cursor_char);
        Some(new_cursor_char)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CachedWgslKey {
    kind: WgslShaderKind,
    wgsl_source: String,
    uniforms: Vec<(String, String)>,
    buffers: Vec<(String, String, bool)>,
    textures: Vec<(String, bool)>,
}

type CachedWgslBlock = (CachedWgslKey, Option<CompilerDiagnostic>);

/// Debounced, cached live WGSL shader checker backed by `hipparchia_core` validators.
#[derive(Debug, Default)]
pub struct LiveWgslChecker {
    dirty_since: Option<Instant>,
    last_checked_code: Option<String>,
    cached_blocks: Vec<CachedWgslBlock>,
    diagnostics: Vec<CompilerDiagnostic>,
}

impl LiveWgslChecker {
    /// Mark buffer dirty (starts / resets debounce timer).
    pub fn mark_dirty(&mut self, now: Instant) {
        self.dirty_since = Some(now);
    }

    /// Immediately validate `code` (used when opening a file or in unit tests).
    pub fn check_now(&mut self, code: &str) {
        self.dirty_since = None;
        if self.last_checked_code.as_deref() == Some(code) {
            return;
        }
        self.last_checked_code = Some(code.to_string());
        self.diagnostics = validate_wgsl_in_rust_source(code, &mut self.cached_blocks);
    }

    /// Run debounced validation if the debounce window has elapsed.
    /// Returns `Some(remaining)` if a timer is still pending so callers can schedule repaint.
    pub fn poll(&mut self, code: &str, now: Instant) -> Option<Duration> {
        let since = self.dirty_since?;
        let elapsed = now.saturating_duration_since(since);
        if elapsed >= WGSL_DEBOUNCE {
            self.check_now(code);
            None
        } else {
            Some(WGSL_DEBOUNCE - elapsed)
        }
    }

    pub fn diagnostics(&self) -> &[CompilerDiagnostic] {
        &self.diagnostics
    }

    pub fn clear(&mut self) {
        self.dirty_since = None;
        self.last_checked_code = None;
        self.cached_blocks.clear();
        self.diagnostics.clear();
    }
}

/// Merge compiler diagnostics and live WGSL diagnostics without blocking compiles.
pub fn merge_diagnostics(
    compiler_diags: &[CompilerDiagnostic],
    wgsl_diags: &[CompilerDiagnostic],
) -> Vec<CompilerDiagnostic> {
    let mut merged = Vec::with_capacity(compiler_diags.len() + wgsl_diags.len());
    merged.extend(compiler_diags.iter().cloned());
    merged.extend(wgsl_diags.iter().cloned());
    merged.sort_by_key(|d| (d.severity, d.line_start, d.column_start));
    merged
}

/// Extract all `PixelShader::new(...)` WGSL strings in `code` and validate each
/// with `hipparchia_core::validate_wgsl`, mapping errors to 1-based Rust file lines/columns.
pub fn validate_wgsl_blocks(code: &str) -> Vec<CompilerDiagnostic> {
    let mut cache = Vec::new();
    validate_wgsl_in_rust_source(code, &mut cache)
}

fn validate_wgsl_in_rust_source(
    code: &str,
    cache: &mut Vec<CachedWgslBlock>,
) -> Vec<CompilerDiagnostic> {
    let blocks = extract_wgsl_blocks(code);
    if blocks.is_empty() {
        cache.clear();
        return Vec::new();
    }

    let lines: Vec<&str> = code.split('\n').collect();
    let mut next_cache = Vec::with_capacity(blocks.len());
    let mut diags = Vec::new();

    for (idx, block) in blocks.iter().enumerate() {
        let key = CachedWgslKey {
            kind: block.kind,
            wgsl_source: block.wgsl_source.clone(),
            uniforms: block.uniforms.clone(),
            buffers: block.buffers.clone(),
            textures: block.textures.clone(),
        };

        // Skip empty placeholder strings while user is just opening r#""#
        if block.wgsl_source.trim().is_empty() {
            next_cache.push((key, None));
            continue;
        }

        // Reuse cached validation result if WGSL text + bindings are unchanged
        let cached_hit = cache.get(idx).and_then(|(prev_key, prev_diag)| {
            if prev_key == &key {
                Some(prev_diag.clone())
            } else {
                None
            }
        });

        let diag = if let Some(prev) = cached_hit {
            if prev.is_none() {
                None
            } else {
                validate_single_block(block, &lines)
            }
        } else {
            validate_single_block(block, &lines)
        };

        if let Some(d) = &diag {
            diags.push(d.clone());
        }
        next_cache.push((key, diag));
    }

    *cache = next_cache;
    diags
}

fn wgsl_elem_type_to_buffer_kind(ty: &str) -> BufferElementKind {
    match ty {
        "vec2f" => BufferElementKind::Float2,
        "vec3f" => BufferElementKind::Float3,
        "vec4f" => BufferElementKind::Float4,
        "mat2x2f" => BufferElementKind::Matrix2,
        "mat3x3f" => BufferElementKind::Matrix3,
        "mat4x4f" => BufferElementKind::Matrix4,
        _ => BufferElementKind::Float,
    }
}

fn validate_single_block(
    block: &WgslShaderBlock,
    rust_lines: &[&str],
) -> Option<CompilerDiagnostic> {
    let uniforms: Vec<(String, UniformValue)> = block
        .uniforms
        .iter()
        .map(|(name, ty)| {
            let val = match ty.as_str() {
                "vec2f" => UniformValue::Vec2([0.0, 0.0]),
                "vec3f" => UniformValue::Vec3([0.0, 0.0, 0.0]),
                "vec4f" => UniformValue::Vec4([0.0, 0.0, 0.0, 0.0]),
                "mat2x2f" => UniformValue::Mat2([[0.0; 2]; 2]),
                "mat3x3f" => UniformValue::Mat3([[0.0; 3]; 3]),
                "mat4x4f" => UniformValue::Mat4([[0.0; 4]; 4]),
                "texture_2d<f32>" => UniformValue::Texture(Texture::default()),
                _ => UniformValue::Float(0.0),
            };
            (name.clone(), val)
        })
        .collect();

    let result = match block.kind {
        WgslShaderKind::Pixel => validate_wgsl(&block.wgsl_source, &uniforms),
        WgslShaderKind::Render => {
            let buffers: Vec<(String, BufferElementKind)> = block
                .buffers
                .iter()
                .map(|(name, ty, _)| (name.clone(), wgsl_elem_type_to_buffer_kind(ty)))
                .collect();
            validate_render_wgsl_with_buffers(&block.wgsl_source, &uniforms, &buffers)
        }
        WgslShaderKind::Compute => {
            let buffers: Vec<(String, BufferElementKind, bool)> = block
                .buffers
                .iter()
                .map(|(name, ty, writable)| {
                    (name.clone(), wgsl_elem_type_to_buffer_kind(ty), *writable)
                })
                .collect();
            validate_compute_wgsl_with_textures(
                &block.wgsl_source,
                &uniforms,
                &buffers,
                &block.textures,
            )
        }
    };

    match result {
        Ok(()) => None,
        Err(err) => {
            let (rust_line, rust_col) =
                map_wgsl_error_to_rust_line_col(block, err.line, err.column);
            let col_end = compute_token_span_end(rust_lines, rust_line, rust_col);
            Some(CompilerDiagnostic {
                severity: DiagnosticSeverity::Error,
                code: Some("WGSL".to_string()),
                message: err.message.clone(),
                label: None,
                notes: Vec::new(),
                line_start: rust_line,
                line_end: rust_line,
                column_start: rust_col,
                column_end: col_end,
                rendered: err.to_string(),
            })
        }
    }
}

/// Map a 1-based `(wgsl_line, wgsl_col)` reported by `naga` inside `block` back
/// to a 1-based `(rust_line, rust_col)` in the enclosing Rust file.
pub fn map_wgsl_error_to_rust_line_col(
    block: &WgslShaderBlock,
    wgsl_line: Option<usize>,
    wgsl_col: Option<usize>,
) -> (usize, usize) {
    match wgsl_line {
        Some(1) => {
            let col = block.start_col + wgsl_col.unwrap_or(1).saturating_sub(1);
            (block.start_line, col.max(1))
        }
        Some(l) if l > 1 => {
            let rust_line = block.start_line + (l - 1);
            (rust_line, wgsl_col.unwrap_or(1).max(1))
        }
        _ => (block.call_line.max(1), block.call_col.max(1)),
    }
}

fn compute_token_span_end(rust_lines: &[&str], line_1: usize, col_1: usize) -> usize {
    let Some(line) = rust_lines.get(line_1.saturating_sub(1)) else {
        return col_1 + 1;
    };
    let chars: Vec<char> = line.chars().collect();
    let start_idx = col_1.saturating_sub(1).min(chars.len());
    if start_idx >= chars.len() {
        return col_1 + 1;
    }
    let mut end_idx = start_idx + 1;
    if chars[start_idx].is_ascii_alphanumeric() || chars[start_idx] == '_' {
        while end_idx < chars.len()
            && (chars[end_idx].is_ascii_alphanumeric() || chars[end_idx] == '_')
        {
            end_idx += 1;
        }
    }
    (end_idx + 1).max(col_1 + 1)
}

// ---------------------------------------------------------------------------
// Buffer scanner: WGSL blocks, Rust structs, fields, locals, fns, enums
// ---------------------------------------------------------------------------

/// Extract all `PixelShader::new(...)` WGSL string blocks and their chained
/// `.uniform("name", expr)` declarations.
pub fn extract_wgsl_blocks(source: &str) -> Vec<WgslShaderBlock> {
    scan_buffer(source).wgsl_blocks
}

/// Perform a single-pass scan of `source` for WGSL blocks, non-code ranges,
/// structs, fields, impl blocks, user enums, functions, and local bindings.
pub fn scan_buffer(source: &str) -> BufferScan {
    let mut scan = BufferScan::default();
    let bytes = source.as_bytes();
    let len = bytes.len();

    // Precompute line start byte offsets for fast O(log N) byte -> (line, col)
    let mut line_starts = vec![0usize];
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            line_starts.push(idx + 1);
        }
    }
    let byte_to_line_col = |byte_pos: usize| -> (usize, usize) {
        let clamped = byte_pos.min(len);
        let line_idx = match line_starts.binary_search(&clamped) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let col = source[line_starts[line_idx]..clamped].chars().count() + 1;
        (line_idx + 1, col)
    };

    // Pass 1: tokenize code outside comments/strings to find non-code ranges
    // and `PixelShader::new(...)` blocks + chained `.uniform(...)` calls.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Tok {
        kind: TokKind,
        start: usize,
        end: usize,
    }
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum TokKind {
        Ident,
        ColonColon,
        Dot,
        LParen,
        RParen,
        LBrace,
        RBrace,
        LBracket,
        RBracket,
        Colon,
        Comma,
        Semi,
        Eq,
        Arrow,
        StringLit,
        Other,
    }

    let mut toks: Vec<Tok> = Vec::new();
    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        // Line comment
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            scan.rust_non_code_ranges.push((start, i));
            continue;
        }
        // Block comment (nested)
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            let mut depth = 1usize;
            while i < len && depth > 0 {
                if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            scan.rust_non_code_ranges.push((start, i));
            continue;
        }
        // Raw string literal r#*"..."#* (or br/cr)
        if let Some((open_end, hashes)) = match_raw_open_bytes(bytes, i) {
            let start = i;
            let mut cur = open_end;
            let mut close_end = len;
            while cur < len {
                if bytes[cur] == b'"' {
                    let mut k = cur + 1;
                    let mut matched = 0usize;
                    while matched < hashes && k < len && bytes[k] == b'#' {
                        matched += 1;
                        k += 1;
                    }
                    if matched == hashes {
                        close_end = k;
                        break;
                    }
                }
                cur += 1;
            }
            scan.rust_non_code_ranges.push((start, close_end));
            toks.push(Tok {
                kind: TokKind::StringLit,
                start,
                end: close_end,
            });
            i = close_end;
            continue;
        }
        // Normal string literal "..."
        if b == b'"' {
            let start = i;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            scan.rust_non_code_ranges.push((start, i));
            toks.push(Tok {
                kind: TokKind::StringLit,
                start,
                end: i,
            });
            continue;
        }
        // Char literal
        if b == b'\'' {
            if i + 2 < len && bytes[i + 1] == b'\\' {
                let start = i;
                let mut j = i + 2;
                while j < len && bytes[j] != b'\'' && bytes[j] != b'\n' {
                    j += 1;
                }
                if j < len && bytes[j] == b'\'' {
                    scan.rust_non_code_ranges.push((start, j + 1));
                    i = j + 1;
                    continue;
                }
            } else if i + 2 < len && bytes[i + 2] == b'\'' {
                scan.rust_non_code_ranges.push((i, i + 3));
                i += 3;
                continue;
            }
        }

        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        if b == b':' && i + 1 < len && bytes[i + 1] == b':' {
            toks.push(Tok {
                kind: TokKind::ColonColon,
                start: i,
                end: i + 2,
            });
            i += 2;
            continue;
        }
        if b == b'-' && i + 1 < len && bytes[i + 1] == b'>' {
            toks.push(Tok {
                kind: TokKind::Arrow,
                start: i,
                end: i + 2,
            });
            i += 2;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(Tok {
                kind: TokKind::Ident,
                start,
                end: i,
            });
            continue;
        }

        let kind = match b {
            b'.' => TokKind::Dot,
            b'(' => TokKind::LParen,
            b')' => TokKind::RParen,
            b'{' => TokKind::LBrace,
            b'}' => TokKind::RBrace,
            b'[' => TokKind::LBracket,
            b']' => TokKind::RBracket,
            b':' => TokKind::Colon,
            b',' => TokKind::Comma,
            b';' => TokKind::Semi,
            b'=' => TokKind::Eq,
            _ => TokKind::Other,
        };
        let step = source[i..].chars().next().map_or(1, char::len_utf8);
        toks.push(Tok {
            kind,
            start: i,
            end: i + step,
        });
        i += step;
    }

    let tok_text = |idx: usize| -> &str { &source[toks[idx].start..toks[idx].end] };

    // Pass 2: Scan structs, enums, impl blocks, fns, local bindings, and Buffer element types
    // first so WGSL `.uniform(...)` / `.buffer(...)` type inference can resolve fields and locals.
    let mut brace_depth = 0usize;
    let mut impl_stack: Vec<(usize, String)> = Vec::new();
    let mut seen_locals: HashSet<String> = HashSet::new();

    let mut idx = 0usize;
    while idx < toks.len() {
        let kind = toks[idx].kind;
        if kind == TokKind::LBrace {
            brace_depth += 1;
            idx += 1;
            continue;
        }
        if kind == TokKind::RBrace {
            brace_depth = brace_depth.saturating_sub(1);
            if let Some(&(impl_depth, _)) = impl_stack.last() {
                if brace_depth < impl_depth {
                    impl_stack.pop();
                }
            }
            idx += 1;
            continue;
        }

        if kind != TokKind::Ident {
            idx += 1;
            continue;
        }

        let word = tok_text(idx);

        // `struct Name { field: Type, ... }`
        if word == "struct" && idx + 1 < toks.len() && toks[idx + 1].kind == TokKind::Ident {
            let struct_name = tok_text(idx + 1).to_string();
            let mut fields = Vec::new();
            let mut j = idx + 2;
            // Skip generics if any
            if j < toks.len() && tok_text(j) == "<" {
                let mut angle = 1usize;
                j += 1;
                while j < toks.len() && angle > 0 {
                    if tok_text(j) == "<" {
                        angle += 1;
                    } else if tok_text(j) == ">" {
                        angle -= 1;
                    }
                    j += 1;
                }
            }
            if j < toks.len() && toks[j].kind == TokKind::LBrace {
                let body_end = find_matching_tok_brace(
                    &toks,
                    j,
                    |k| k.kind == TokKind::LBrace,
                    |k| k.kind == TokKind::RBrace,
                );
                let mut f = j + 1;
                while f < body_end {
                    // Optional `pub`
                    if toks[f].kind == TokKind::Ident && tok_text(f) == "pub" {
                        f += 1;
                        if f < body_end && toks[f].kind == TokKind::LParen {
                            while f < body_end && toks[f].kind != TokKind::RParen {
                                f += 1;
                            }
                            f += 1;
                        }
                    }
                    if f + 2 < body_end
                        && toks[f].kind == TokKind::Ident
                        && toks[f + 1].kind == TokKind::Colon
                    {
                        let fname = tok_text(f).to_string();
                        let ty_start = toks[f + 2].start;
                        let mut te = f + 2;
                        let mut angle = 0usize;
                        let mut paren = 0usize;
                        let mut bracket = 0usize;
                        while te < body_end {
                            let tt = tok_text(te);
                            if tt == "<" {
                                angle += 1;
                            } else if tt == ">" {
                                angle = angle.saturating_sub(1);
                            } else if toks[te].kind == TokKind::LParen {
                                paren += 1;
                            } else if toks[te].kind == TokKind::RParen {
                                paren = paren.saturating_sub(1);
                            } else if toks[te].kind == TokKind::LBracket {
                                bracket += 1;
                            } else if toks[te].kind == TokKind::RBracket {
                                bracket = bracket.saturating_sub(1);
                            } else if toks[te].kind == TokKind::Comma
                                && angle == 0
                                && paren == 0
                                && bracket == 0
                            {
                                break;
                            }
                            te += 1;
                        }
                        if te > f + 2 {
                            let ty_str = compact_ws(&source[ty_start..toks[te - 1].end]);
                            let receiver_kind = classify_receiver_type(&ty_str);
                            fields.push(StructFieldInfo {
                                name: fname,
                                ty: ty_str,
                                receiver_kind,
                            });
                        }
                        f = if te < body_end { te + 1 } else { body_end };
                    } else {
                        f += 1;
                    }
                }
            }
            scan.structs.push(StructInfo {
                name: struct_name,
                fields,
            });
            idx += 2;
            continue;
        }

        // `enum Name { A, B, ... }`
        if word == "enum" && idx + 1 < toks.len() && toks[idx + 1].kind == TokKind::Ident {
            let enum_name = tok_text(idx + 1).to_string();
            let mut variants = Vec::new();
            if idx + 2 < toks.len() && toks[idx + 2].kind == TokKind::LBrace {
                let body_end = find_matching_tok_brace(
                    &toks,
                    idx + 2,
                    |k| k.kind == TokKind::LBrace,
                    |k| k.kind == TokKind::RBrace,
                );
                let mut v = idx + 3;
                let mut inner_depth = 0usize;
                let mut expect_variant = true;
                while v < body_end {
                    match toks[v].kind {
                        TokKind::LBrace | TokKind::LParen => inner_depth += 1,
                        TokKind::RBrace | TokKind::RParen => {
                            inner_depth = inner_depth.saturating_sub(1)
                        }
                        TokKind::Comma if inner_depth == 0 => expect_variant = true,
                        TokKind::Ident if inner_depth == 0 && expect_variant => {
                            let vname = tok_text(v);
                            if vname.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                                variants.push(vname.to_string());
                                expect_variant = false;
                            }
                        }
                        _ => {}
                    }
                    v += 1;
                }
            }
            scan.enums.push(UserEnumInfo {
                name: enum_name,
                variants,
            });
            idx += 2;
            continue;
        }

        // `impl [Trait for] Type { ... }`
        if word == "impl" && brace_depth == 0 {
            let mut j = idx + 1;
            // Skip generics `impl<T>`
            if j < toks.len() && tok_text(j) == "<" {
                let mut angle = 1usize;
                j += 1;
                while j < toks.len() && angle > 0 {
                    if tok_text(j) == "<" {
                        angle += 1;
                    } else if tok_text(j) == ">" {
                        angle -= 1;
                    }
                    j += 1;
                }
            }
            let mut saw_for = false;
            let mut trait_name: Option<String> = None;
            let mut target_type: Option<String> = None;
            while j < toks.len() && toks[j].kind != TokKind::LBrace && toks[j].kind != TokKind::Semi
            {
                if toks[j].kind == TokKind::Ident {
                    let w = tok_text(j);
                    if w == "for" {
                        saw_for = true;
                    } else if saw_for {
                        if target_type.is_none() {
                            target_type = Some(w.to_string());
                        }
                    } else {
                        trait_name = Some(w.to_string());
                    }
                }
                j += 1;
            }
            let resolved_target = if saw_for {
                if trait_name.as_deref() == Some("Thing") {
                    if let Some(tname) = &target_type {
                        scan.thing_structs.insert(tname.clone());
                    }
                }
                target_type
            } else {
                trait_name
            };
            if let Some(tname) = resolved_target {
                if j < toks.len() && toks[j].kind == TokKind::LBrace {
                    let end_tok = find_matching_tok_brace(
                        &toks,
                        j,
                        |k| k.kind == TokKind::LBrace,
                        |k| k.kind == TokKind::RBrace,
                    );
                    let end_byte = toks.get(end_tok).map_or(len, |tk| tk.end);
                    scan.impl_spans.push(ImplSpan {
                        target_struct: tname.clone(),
                        start: toks[j].start,
                        end: end_byte,
                    });
                    impl_stack.push((brace_depth + 1, tname));
                }
            }
            idx += 1;
            continue;
        }

        // `fn name(params) [-> Ret]`
        if word == "fn" && idx + 2 < toks.len() && toks[idx + 1].kind == TokKind::Ident {
            let fn_name = tok_text(idx + 1).to_string();
            let mut p = idx + 2;
            // Skip generics
            if p < toks.len() && tok_text(p) == "<" {
                let mut angle = 1usize;
                p += 1;
                while p < toks.len() && angle > 0 {
                    if tok_text(p) == "<" {
                        angle += 1;
                    } else if tok_text(p) == ">" {
                        angle -= 1;
                    }
                    p += 1;
                }
            }
            if p < toks.len() && toks[p].kind == TokKind::LParen {
                let lparen = p;
                let mut depth = 1usize;
                p += 1;
                while p < toks.len() && depth > 0 {
                    match toks[p].kind {
                        TokKind::LParen => depth += 1,
                        TokKind::RParen => depth -= 1,
                        _ => {}
                    }
                    p += 1;
                }
                let rparen = p.saturating_sub(1);

                // Extract parameter names/types into locals
                let mut a = lparen + 1;
                while a < rparen {
                    if toks[a].kind == TokKind::Ident && tok_text(a) == "mut" {
                        a += 1;
                    }
                    if a + 2 < rparen
                        && toks[a].kind == TokKind::Ident
                        && toks[a + 1].kind == TokKind::Colon
                    {
                        let pname = tok_text(a);
                        if pname != "self" {
                            let ty_start = toks[a + 2].start;
                            let mut te = a + 2;
                            while te < rparen && toks[te].kind != TokKind::Comma {
                                te += 1;
                            }
                            if te > a + 2 {
                                let ty = compact_ws(&source[ty_start..toks[te - 1].end]);
                                if seen_locals.insert(pname.to_string()) {
                                    scan.locals.push(LocalBindingInfo {
                                        name: pname.to_string(),
                                        receiver_kind: classify_receiver_type(&ty),
                                        ty,
                                    });
                                }
                            }
                            a = te + 1;
                            continue;
                        }
                    }
                    a += 1;
                }

                // Optional return type `-> Ret`
                let mut sig_end = toks[rparen].end;
                if p < toks.len() && toks[p].kind == TokKind::Arrow {
                    let mut r = p + 1;
                    while r < toks.len()
                        && toks[r].kind != TokKind::LBrace
                        && toks[r].kind != TokKind::Semi
                    {
                        sig_end = toks[r].end;
                        r += 1;
                    }
                }
                let sig = compact_ws(&source[toks[idx].start..sig_end]);
                let owner = impl_stack.last().map(|(_, s)| s.clone());
                scan.fns.push(UserFnInfo {
                    name: fn_name,
                    signature: sig,
                    owner,
                });
            }
            idx += 2;
            continue;
        }

        // `let [mut] ident [: Type] [= init]`
        if word == "let" && idx + 1 < toks.len() {
            let mut j = idx + 1;
            if toks[j].kind == TokKind::Ident && tok_text(j) == "mut" {
                j += 1;
            }
            if j < toks.len() && toks[j].kind == TokKind::Ident {
                let vname = tok_text(j).to_string();
                let mut ty_str = String::new();
                let mut k = j + 1;
                if k < toks.len() && toks[k].kind == TokKind::Colon {
                    let ty_start = toks.get(k + 1).map(|t| t.start);
                    k += 1;
                    let mut angle = 0usize;
                    while k < toks.len()
                        && !((toks[k].kind == TokKind::Eq || toks[k].kind == TokKind::Semi)
                            && angle == 0)
                    {
                        if tok_text(k) == "<" {
                            angle += 1;
                        } else if tok_text(k) == ">" {
                            angle = angle.saturating_sub(1);
                        }
                        k += 1;
                    }
                    if let Some(ts) = ty_start {
                        if k > j + 2 {
                            ty_str = compact_ws(&source[ts..toks[k - 1].end]);
                        }
                    }
                }
                if k < toks.len() && toks[k].kind == TokKind::Eq {
                    let rhs_start = toks.get(k + 1).map(|t| t.start);
                    let mut r = k + 1;
                    while r < toks.len() && toks[r].kind != TokKind::Semi {
                        r += 1;
                    }
                    if let Some(rs) = rhs_start {
                        if r > k + 1 {
                            let rhs = &source[rs..toks[r - 1].end];
                            if ty_str.is_empty() {
                                ty_str = infer_rust_expr_type(rhs, &scan.fns).unwrap_or_default();
                            }
                            if let Some(elem_ty) =
                                infer_buffer_constructor_elem_type(rhs, &scan.locals)
                            {
                                scan.buffer_elem_types
                                    .insert(vname.clone(), elem_ty.to_string());
                            }
                        }
                    }
                }
                if vname != "_" && seen_locals.insert(vname.clone()) {
                    let receiver_kind = classify_receiver_type(&ty_str);
                    scan.locals.push(LocalBindingInfo {
                        name: vname,
                        ty: ty_str,
                        receiver_kind,
                    });
                }
            }
            idx += 1;
            continue;
        }

        // `self.<field> = Buffer::new::<T>(...)` / `Buffer::from_slice(...)`
        if word == "self"
            && idx + 4 < toks.len()
            && toks[idx + 1].kind == TokKind::Dot
            && toks[idx + 2].kind == TokKind::Ident
            && toks[idx + 3].kind == TokKind::Eq
        {
            let fname = tok_text(idx + 2);
            let rhs_start = toks[idx + 4].start;
            let mut r = idx + 4;
            while r < toks.len() && toks[r].kind != TokKind::Semi {
                r += 1;
            }
            if r > idx + 4 {
                let rhs = &source[rhs_start..toks[r - 1].end];
                if let Some(elem_ty) = infer_buffer_constructor_elem_type(rhs, &scan.locals) {
                    scan.buffer_elem_types
                        .insert(format!("self.{fname}"), elem_ty.to_string());
                    scan.buffer_elem_types
                        .entry(fname.to_string())
                        .or_insert_with(|| elem_ty.to_string());
                }
            }
        } else if idx + 2 < toks.len() && toks[idx + 1].kind == TokKind::Eq {
            let rhs_start = toks[idx + 2].start;
            let mut r = idx + 2;
            while r < toks.len() && toks[r].kind != TokKind::Semi {
                r += 1;
            }
            if r > idx + 2 {
                let rhs = &source[rhs_start..toks[r - 1].end];
                if let Some(elem_ty) = infer_buffer_constructor_elem_type(rhs, &scan.locals) {
                    scan.buffer_elem_types
                        .insert(word.to_string(), elem_ty.to_string());
                }
            }
        }

        // `for ident in ...`
        if word == "for" && idx + 2 < toks.len() && toks[idx + 1].kind == TokKind::Ident {
            let vname = tok_text(idx + 1);
            if vname != "_" && tok_text(idx + 2) == "in" && seen_locals.insert(vname.to_string()) {
                scan.locals.push(LocalBindingInfo {
                    name: vname.to_string(),
                    ty: String::new(),
                    receiver_kind: None,
                });
            }
        }

        idx += 1;
    }

    // Pass 3: Extract `PixelShader::new`, `RenderShader::new`, and `ComputeShader::new`
    // blocks along with chained `.uniform` / `.buffer` / `.buffer_read` / `.texture` /
    // `.texture_read` / `.highlight` calls.
    let mut block_owners: Vec<Option<String>> = Vec::new();
    let mut t = 0usize;
    while t < toks.len() {
        let shader_kind = if toks[t].kind == TokKind::Ident {
            match tok_text(t) {
                "PixelShader" => Some(WgslShaderKind::Pixel),
                "RenderShader" => Some(WgslShaderKind::Render),
                "ComputeShader" => Some(WgslShaderKind::Compute),
                _ => None,
            }
        } else {
            None
        };
        if let Some(shader_kind) = shader_kind {
            if t + 4 < toks.len()
                && toks[t + 1].kind == TokKind::ColonColon
                && toks[t + 2].kind == TokKind::Ident
                && tok_text(t + 2) == "new"
                && toks[t + 3].kind == TokKind::LParen
                && toks[t + 4].kind == TokKind::StringLit
            {
                let str_tok = &toks[t + 4];
                if let Some((content_start, content_end, is_raw, wgsl_source)) =
                    extract_string_literal_contents(source, str_tok.start, str_tok.end)
                {
                    let (call_line, call_col) = byte_to_line_col(toks[t].start);
                    let (start_line, start_col) = byte_to_line_col(content_start);

                    // Record optional assignment target (`self.shader = ...` or `let s = ...`)
                    // so imperative `.add_uniform` / `.add_buffer` / `.add_texture` calls can
                    // attach to the exact shader even when a sketch has multiple shaders.
                    let owner = if t >= 2 && toks[t - 1].kind == TokKind::Eq {
                        if t >= 4
                            && toks[t - 4].kind == TokKind::Ident
                            && tok_text(t - 4) == "self"
                            && toks[t - 3].kind == TokKind::Dot
                            && toks[t - 2].kind == TokKind::Ident
                        {
                            Some(format!("self.{}", tok_text(t - 2)))
                        } else if toks[t - 2].kind == TokKind::Ident {
                            Some(tok_text(t - 2).to_string())
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    // Find matching `)` for `<Shader>::new(...)`
                    let mut after = t + 4;
                    let mut new_depth = 1usize;
                    while after < toks.len() && new_depth > 0 {
                        match toks[after].kind {
                            TokKind::LParen => new_depth += 1,
                            TokKind::RParen => new_depth -= 1,
                            _ => {}
                        }
                        after += 1;
                    }

                    // Collect chained `.uniform`, `.buffer`, `.buffer_read`, `.texture`,
                    // `.texture_read`, `.highlight` calls in any order.
                    let mut uniforms = Vec::new();
                    let mut buffers = Vec::new();
                    let mut textures = Vec::new();
                    while after + 2 < toks.len()
                        && toks[after].kind == TokKind::Dot
                        && toks[after + 1].kind == TokKind::Ident
                        && toks[after + 2].kind == TokKind::LParen
                    {
                        let method = tok_text(after + 1);
                        if !matches!(
                            method,
                            "uniform"
                                | "buffer"
                                | "buffer_read"
                                | "texture"
                                | "texture_read"
                                | "highlight"
                        ) {
                            break;
                        }
                        let call_byte = toks[after].start;
                        let mut p = after + 3;
                        let mut depth = 1usize;
                        let arg_start = p;
                        let mut comma_pos = None;
                        let mut call_end = toks.len();
                        while p < toks.len() && depth > 0 {
                            match toks[p].kind {
                                TokKind::LParen => depth += 1,
                                TokKind::RParen => {
                                    depth -= 1;
                                    if depth == 0 {
                                        call_end = p;
                                        break;
                                    }
                                }
                                TokKind::Comma if depth == 1 && comma_pos.is_none() => {
                                    comma_pos = Some(p);
                                }
                                _ => {}
                            }
                            p += 1;
                        }
                        if method != "highlight"
                            && arg_start < call_end
                            && toks[arg_start].kind == TokKind::StringLit
                        {
                            if let Some((_, _, _, b_name)) = extract_string_literal_contents(
                                source,
                                toks[arg_start].start,
                                toks[arg_start].end,
                            ) {
                                let expr = if let Some(c) = comma_pos {
                                    if c + 1 < call_end {
                                        &source[toks[c + 1].start..toks[call_end - 1].end]
                                    } else {
                                        ""
                                    }
                                } else {
                                    ""
                                };
                                if !b_name.is_empty() {
                                    match method {
                                        "uniform" => {
                                            let wgsl_ty =
                                                infer_uniform_wgsl_type(expr, call_byte, &scan);
                                            if !uniforms.iter().any(|(n, _)| n == &b_name) {
                                                uniforms.push((b_name, wgsl_ty.to_string()));
                                            }
                                        }
                                        "buffer" | "buffer_read" => {
                                            let writable = shader_kind == WgslShaderKind::Compute
                                                && method == "buffer";
                                            let elem_ty = infer_buffer_elem_wgsl_type(expr, &scan);
                                            if !buffers.iter().any(|(n, _, _)| n == &b_name) {
                                                buffers.push((
                                                    b_name,
                                                    elem_ty.to_string(),
                                                    writable,
                                                ));
                                            }
                                        }
                                        "texture" | "texture_read" => {
                                            let writable = method == "texture";
                                            if !textures.iter().any(|(n, _)| n == &b_name) {
                                                textures.push((b_name, writable));
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        after = if call_end < toks.len() {
                            call_end + 1
                        } else {
                            toks.len()
                        };
                    }

                    scan.wgsl_blocks.push(WgslShaderBlock {
                        kind: shader_kind,
                        content_start,
                        content_end,
                        start_line,
                        start_col,
                        call_line,
                        call_col,
                        is_raw,
                        wgsl_source,
                        uniforms,
                        buffers,
                        textures,
                    });
                    block_owners.push(owner);
                }
            }
        }
        t += 1;
    }

    // Attach imperative `.add_uniform` / `.add_buffer` / `.add_buffer_read` /
    // `.add_texture` / `.add_texture_read` calls to matching shader blocks.
    if !scan.wgsl_blocks.is_empty() {
        let mut extra_uniforms: Vec<(usize, String, String)> = Vec::new();
        let mut extra_buffers: Vec<(usize, String, String, bool)> = Vec::new();
        let mut extra_textures: Vec<(usize, String, bool)> = Vec::new();

        let mut k = 0usize;
        while k + 4 < toks.len() {
            if toks[k].kind == TokKind::Dot
                && toks[k + 1].kind == TokKind::Ident
                && toks[k + 2].kind == TokKind::LParen
                && toks[k + 3].kind == TokKind::StringLit
            {
                let method = tok_text(k + 1);
                if matches!(
                    method,
                    "add_uniform"
                        | "add_buffer"
                        | "add_buffer_read"
                        | "add_texture"
                        | "add_texture_read"
                ) {
                    let receiver = if k >= 3
                        && toks[k - 3].kind == TokKind::Ident
                        && tok_text(k - 3) == "self"
                        && toks[k - 2].kind == TokKind::Dot
                        && toks[k - 1].kind == TokKind::Ident
                    {
                        Some(format!("self.{}", tok_text(k - 1)))
                    } else if k >= 1 && toks[k - 1].kind == TokKind::Ident {
                        Some(tok_text(k - 1).to_string())
                    } else {
                        None
                    };
                    let target_idx = receiver
                        .as_deref()
                        .and_then(|r| block_owners.iter().position(|o| o.as_deref() == Some(r)))
                        .or_else(|| (scan.wgsl_blocks.len() == 1).then_some(0));

                    if let Some(b_idx) = target_idx {
                        let call_byte = toks[k].start;
                        let mut p = k + 3;
                        let mut depth = 1usize;
                        let mut comma_pos = None;
                        let mut call_end = toks.len();
                        while p < toks.len() && depth > 0 {
                            match toks[p].kind {
                                TokKind::LParen => depth += 1,
                                TokKind::RParen => {
                                    depth -= 1;
                                    if depth == 0 {
                                        call_end = p;
                                        break;
                                    }
                                }
                                TokKind::Comma if depth == 1 && comma_pos.is_none() => {
                                    comma_pos = Some(p);
                                }
                                _ => {}
                            }
                            p += 1;
                        }
                        if let Some((_, _, _, b_name)) = extract_string_literal_contents(
                            source,
                            toks[k + 3].start,
                            toks[k + 3].end,
                        ) {
                            let expr = if let Some(c) = comma_pos {
                                if c + 1 < call_end {
                                    &source[toks[c + 1].start..toks[call_end - 1].end]
                                } else {
                                    ""
                                }
                            } else {
                                ""
                            };
                            if !b_name.is_empty() {
                                match method {
                                    "add_uniform" => {
                                        let wgsl_ty =
                                            infer_uniform_wgsl_type(expr, call_byte, &scan);
                                        extra_uniforms.push((b_idx, b_name, wgsl_ty.to_string()));
                                    }
                                    "add_buffer" | "add_buffer_read" => {
                                        let writable = scan.wgsl_blocks[b_idx].kind
                                            == WgslShaderKind::Compute
                                            && method == "add_buffer";
                                        let elem_ty = infer_buffer_elem_wgsl_type(expr, &scan);
                                        extra_buffers.push((
                                            b_idx,
                                            b_name,
                                            elem_ty.to_string(),
                                            writable,
                                        ));
                                    }
                                    "add_texture" | "add_texture_read" => {
                                        let writable = method == "add_texture";
                                        extra_textures.push((b_idx, b_name, writable));
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
            k += 1;
        }

        for (b_idx, u_name, wgsl_ty) in extra_uniforms {
            let ulist = &mut scan.wgsl_blocks[b_idx].uniforms;
            if !ulist.iter().any(|(n, _)| n == &u_name) {
                ulist.push((u_name, wgsl_ty));
            }
        }
        for (b_idx, b_name, elem_ty, writable) in extra_buffers {
            let blist = &mut scan.wgsl_blocks[b_idx].buffers;
            if !blist.iter().any(|(n, _, _)| n == &b_name) {
                blist.push((b_name, elem_ty, writable));
            }
        }
        for (b_idx, t_name, writable) in extra_textures {
            let tlist = &mut scan.wgsl_blocks[b_idx].textures;
            if !tlist.iter().any(|(n, _)| n == &t_name) {
                tlist.push((t_name, writable));
            }
        }
    }

    scan
}

fn find_matching_tok_brace<T>(
    toks: &[T],
    open_idx: usize,
    is_open: impl Fn(&T) -> bool,
    is_close: impl Fn(&T) -> bool,
) -> usize {
    let mut depth = 0usize;
    for (idx, tok) in toks.iter().enumerate().skip(open_idx) {
        if is_open(tok) {
            depth += 1;
        } else if is_close(tok) {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return idx;
            }
        }
    }
    toks.len().saturating_sub(1)
}

fn match_raw_open_bytes(bytes: &[u8], pos: usize) -> Option<(usize, usize)> {
    let len = bytes.len();
    let r_idx = if pos < len && bytes[pos] == b'r' {
        pos
    } else if pos + 1 < len && (bytes[pos] == b'b' || bytes[pos] == b'c') && bytes[pos + 1] == b'r'
    {
        pos + 1
    } else {
        return None;
    };
    let mut j = r_idx + 1;
    let mut hashes = 0usize;
    while j < len && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j < len && bytes[j] == b'"' {
        Some((j + 1, hashes))
    } else {
        None
    }
}

fn extract_string_literal_contents(
    source: &str,
    tok_start: usize,
    tok_end: usize,
) -> Option<(usize, usize, bool, String)> {
    let slice = &source[tok_start..tok_end];
    let bytes = slice.as_bytes();
    if let Some((open_end_rel, hashes)) = match_raw_open_bytes(bytes, 0) {
        let content_start = tok_start + open_end_rel;
        // Closing delimiter is `"` + hashes `#` if properly closed
        let close_len = 1 + hashes;
        let has_close = slice.len() >= open_end_rel + close_len
            && bytes[slice.len() - close_len] == b'"'
            && bytes[slice.len() - hashes..].iter().all(|&b| b == b'#');
        let content_end = if has_close {
            tok_end - close_len
        } else {
            tok_end
        };
        let wgsl = source[content_start..content_end].to_string();
        return Some((content_start, content_end, true, wgsl));
    }
    if bytes.first() == Some(&b'"') {
        let content_start = tok_start + 1;
        let content_end = if slice.len() >= 2 && bytes.last() == Some(&b'"') {
            tok_end - 1
        } else {
            tok_end
        };
        let raw = &source[content_start..content_end];
        let unescaped = unescape_rust_string(raw);
        return Some((content_start, content_end, false, unescaped));
    }
    None
}

fn unescape_rust_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => break,
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn is_simple_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn strip_balanced_parens(s: &str) -> Option<&str> {
    if !s.starts_with('(') || !s.ends_with(')') {
        return None;
    }
    let mut depth = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 && idx + 1 < s.len() {
                    return None;
                }
            }
            _ => {}
        }
    }
    (depth == 0).then(|| &s[1..s.len() - 1])
}

fn strip_expr_wrappers(expr: &str) -> &str {
    let mut trimmed = expr.trim().trim_end_matches(',').trim();
    for _ in 0..8 {
        let prev = trimmed;
        if let Some(rest) = trimmed.strip_prefix('&') {
            trimmed = rest.trim_start();
            if let Some(after_mut) = trimmed.strip_prefix("mut") {
                if after_mut.starts_with(|c: char| c.is_whitespace() || c == '(') {
                    trimmed = after_mut.trim_start();
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix('*') {
            trimmed = rest.trim_start();
        } else if let Some(inner) = strip_balanced_parens(trimmed) {
            trimmed = inner.trim();
        } else if let Some(rest) = trimmed.strip_prefix("UniformValue::from") {
            if let Some(inner) = strip_balanced_parens(rest.trim()) {
                trimmed = inner.trim();
            }
        }
        if trimmed == prev {
            break;
        }
    }
    trimmed
}

fn rust_type_to_wgsl_uniform_type(ty: &str) -> Option<&'static str> {
    let clean = ty
        .trim()
        .trim_start_matches('&')
        .trim()
        .trim_start_matches("mut ")
        .trim();
    if clean.is_empty() {
        return None;
    }
    if clean.starts_with('[') && clean.ends_with(']') {
        let compact: String = clean.chars().filter(|c| !c.is_whitespace()).collect();
        return match compact.as_str() {
            "[f32;2]" => Some("vec2f"),
            "[f32;3]" => Some("vec3f"),
            "[f32;4]" => Some("vec4f"),
            _ => None,
        };
    }
    let base = clean.rsplit("::").next().unwrap_or(clean).trim();
    match base {
        "Texture" => Some("texture_2d<f32>"),
        "Float2" | "Vec2" => Some("vec2f"),
        "Float3" | "Vec3" => Some("vec3f"),
        "Float4" | "Vec4" => Some("vec4f"),
        "Matrix2" | "Float2x2" => Some("mat2x2f"),
        "Matrix3" | "Float3x3" => Some("mat3x3f"),
        "Matrix4" | "Float4x4" => Some("mat4x4f"),
        "f32" | "Float" => Some("f32"),
        _ => None,
    }
}

fn rust_buffer_elem_to_wgsl(ty: &str) -> Option<&'static str> {
    match rust_type_to_wgsl_uniform_type(ty) {
        Some("texture_2d<f32>") | None => None,
        other => other,
    }
}

fn extract_turbofish_type<'a>(expr: &'a str, prefix: &str) -> Option<&'a str> {
    let pos = expr.find(prefix)?;
    let rest = &expr[pos + prefix.len()..];
    let rest = rest.trim_start();
    let rest = rest.strip_prefix("::<")?;
    let mut depth = 1usize;
    for (idx, ch) in rest.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => {
                depth -= 1;
                if depth == 0 {
                    return Some(rest[..idx].trim());
                }
            }
            _ => {}
        }
    }
    None
}

fn infer_buffer_constructor_elem_type(
    rhs: &str,
    locals: &[LocalBindingInfo],
) -> Option<&'static str> {
    let trimmed = strip_expr_wrappers(rhs);
    let trimmed = trimmed
        .strip_suffix(".clone()")
        .map_or(trimmed, str::trim_end);
    if !trimmed.contains("Buffer::") {
        return None;
    }
    if let Some(ty) = extract_turbofish_type(trimmed, "Buffer::new")
        .or_else(|| extract_turbofish_type(trimmed, "Buffer::from_slice"))
    {
        if let Some(wgsl_ty) = rust_buffer_elem_to_wgsl(ty) {
            return Some(wgsl_ty);
        }
    }
    // Check `Buffer::from_slice(&[Float4::new(...), ...])` or `&local_slice`
    if let Some(pos) = trimmed.find("Buffer::from_slice") {
        let rest = &trimmed[pos + "Buffer::from_slice".len()..];
        if let Some(open) = rest.find('(') {
            let args = rest[open + 1..].trim().trim_end_matches(')').trim();
            for (needle, wgsl_ty) in [
                ("Matrix4::", "mat4x4f"),
                ("Float4x4::", "mat4x4f"),
                ("Matrix3::", "mat3x3f"),
                ("Float3x3::", "mat3x3f"),
                ("Matrix2::", "mat2x2f"),
                ("Float2x2::", "mat2x2f"),
                ("Float4::", "vec4f"),
                ("Vec4::", "vec4f"),
                ("Float3::", "vec3f"),
                ("Vec3::", "vec3f"),
                ("Float2::", "vec2f"),
                ("Vec2::", "vec2f"),
                ("Float::", "f32"),
            ] {
                if args.contains(needle) {
                    return Some(wgsl_ty);
                }
            }
            let arg_base = strip_expr_wrappers(args);
            if is_simple_ident(arg_base) {
                if let Some(loc) = locals.iter().find(|l| l.name == arg_base) {
                    if let Some(inner) = loc
                        .ty
                        .split_once('<')
                        .and_then(|(_, after)| after.rsplit_once('>').map(|(i, _)| i))
                        .or_else(|| loc.ty.strip_prefix('[').and_then(|s| s.split(';').next()))
                    {
                        if let Some(wgsl_ty) = rust_buffer_elem_to_wgsl(inner) {
                            return Some(wgsl_ty);
                        }
                    }
                }
            }
        }
    }
    None
}

fn infer_buffer_elem_wgsl_type(expr: &str, scan: &BufferScan) -> &'static str {
    if let Some(ty) = infer_buffer_constructor_elem_type(expr, &scan.locals) {
        return ty;
    }
    let trimmed = strip_expr_wrappers(expr);
    let base = trimmed
        .strip_suffix(".clone()")
        .map_or(trimmed, str::trim_end);
    let normalized: String = base.chars().filter(|c| !c.is_whitespace()).collect();
    if let Some(found) = scan.buffer_elem_types.get(&normalized) {
        return match found.as_str() {
            "vec2f" => "vec2f",
            "vec3f" => "vec3f",
            "vec4f" => "vec4f",
            "mat2x2f" => "mat2x2f",
            "mat3x3f" => "mat3x3f",
            "mat4x4f" => "mat4x4f",
            _ => "f32",
        };
    }
    if let Some((_, field)) = normalized.rsplit_once('.') {
        if let Some(found) = scan.buffer_elem_types.get(field) {
            return match found.as_str() {
                "vec2f" => "vec2f",
                "vec3f" => "vec3f",
                "vec4f" => "vec4f",
                "mat2x2f" => "mat2x2f",
                "mat3x3f" => "mat3x3f",
                "mat4x4f" => "mat4x4f",
                _ => "f32",
            };
        }
    }
    "f32"
}

fn infer_array_literal_wgsl_type(trimmed: &str) -> Option<&'static str> {
    if !trimmed.starts_with('[') || !trimmed.ends_with(']') {
        return None;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut depth = 0usize;
    let mut commas = 0usize;
    let mut semi_pos = None;
    for (idx, ch) in inner.char_indices() {
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => commas += 1,
            ';' if depth == 0 && semi_pos.is_none() => semi_pos = Some(idx),
            _ => {}
        }
    }
    if let Some(semi) = semi_pos {
        return match inner[semi + 1..].trim() {
            "2" => Some("vec2f"),
            "3" => Some("vec3f"),
            "4" => Some("vec4f"),
            _ => None,
        };
    }
    match commas {
        1 => Some("vec2f"),
        2 => Some("vec3f"),
        3 => Some("vec4f"),
        _ => None,
    }
}

fn infer_constructor_wgsl_type(trimmed: &str) -> Option<&'static str> {
    let open = trimmed.find('(')?;
    let head = trimmed[..open].trim();
    if head.is_empty()
        || !head
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
    {
        return None;
    }
    let segments: Vec<&str> = head.split("::").collect();
    let last = *segments.last()?;
    let prev = if segments.len() >= 2 {
        Some(segments[segments.len() - 2])
    } else {
        None
    };

    if prev == Some("UniformValue") {
        return match last {
            "Texture" => Some("texture_2d<f32>"),
            "Mat4" => Some("mat4x4f"),
            "Mat3" => Some("mat3x3f"),
            "Mat2" => Some("mat2x2f"),
            "Vec4" => Some("vec4f"),
            "Vec3" => Some("vec3f"),
            "Vec2" => Some("vec2f"),
            "Float" => Some("f32"),
            _ => None,
        };
    }

    if let Some(ty_name) = prev {
        match ty_name {
            "Texture" => return Some("texture_2d<f32>"),
            "Matrix4" | "Float4x4" => return Some("mat4x4f"),
            "Matrix3" | "Float3x3" => return Some("mat3x3f"),
            "Matrix2" | "Float2x2" => return Some("mat2x2f"),
            "Float4" | "Vec4" => return Some("vec4f"),
            "Float3" | "Vec3" => return Some("vec3f"),
            "Float2" | "Vec2" => return Some("vec2f"),
            "Float" => return Some("f32"),
            _ => {}
        }
    }

    match last {
        "canvas_to_texture" | "canvas_to_texture_new" => Some("texture_2d<f32>"),
        _ => None,
    }
}

fn infer_uniform_wgsl_type(expr: &str, call_byte: usize, scan: &BufferScan) -> &'static str {
    let trimmed = strip_expr_wrappers(expr);

    if let Some(wgsl_ty) = infer_constructor_wgsl_type(trimmed) {
        return wgsl_ty;
    }

    if let Some(wgsl_ty) = infer_array_literal_wgsl_type(trimmed) {
        return wgsl_ty;
    }

    // Strip trailing `.clone()` and Texture sampling modifier chains (`.linear()`, etc.)
    let mut base = trimmed;
    let mut saw_texture_method = false;
    loop {
        let stripped = base.trim_end();
        if let Some(prefix) = stripped.strip_suffix(".clone()") {
            base = prefix.trim_end();
            continue;
        }
        let mut matched_tex = false;
        for suffix in [".linear()", ".nearest()", ".repeat()", ".clamp()"] {
            if let Some(prefix) = stripped.strip_suffix(suffix) {
                base = prefix.trim_end();
                saw_texture_method = true;
                matched_tex = true;
                break;
            }
        }
        if !matched_tex {
            break;
        }
    }
    if saw_texture_method {
        return "texture_2d<f32>";
    }

    // Struct field access: `self.<field>` or `<var>.<field>`
    if let Some((owner_raw, field_raw)) = base.rsplit_once('.') {
        let owner = owner_raw.trim();
        let field = field_raw.trim();
        if is_simple_ident(field) {
            if owner == "self" {
                if let Some(struct_name) = scan
                    .impl_spans
                    .iter()
                    .rev()
                    .find(|sp| call_byte >= sp.start && call_byte <= sp.end)
                    .map(|sp| sp.target_struct.as_str())
                {
                    if let Some(st) = scan.structs.iter().find(|s| s.name == struct_name) {
                        if let Some(f) = st.fields.iter().find(|f| f.name == field) {
                            if let Some(wgsl_ty) = rust_type_to_wgsl_uniform_type(&f.ty) {
                                return wgsl_ty;
                            }
                        }
                    }
                }
                for st in &scan.structs {
                    if let Some(f) = st.fields.iter().find(|f| f.name == field) {
                        if let Some(wgsl_ty) = rust_type_to_wgsl_uniform_type(&f.ty) {
                            return wgsl_ty;
                        }
                    }
                }
            } else if is_simple_ident(owner) {
                if let Some(local) = scan.locals.iter().find(|l| l.name == owner) {
                    if let Some(struct_name) = &local.receiver_kind {
                        if let Some(st) = scan.structs.iter().find(|s| &s.name == struct_name) {
                            if let Some(f) = st.fields.iter().find(|f| f.name == field) {
                                if let Some(wgsl_ty) = rust_type_to_wgsl_uniform_type(&f.ty) {
                                    return wgsl_ty;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Local variable or parameter: `<ident>`
    if is_simple_ident(base) {
        if let Some(local) = scan.locals.iter().find(|l| l.name == base) {
            if let Some(wgsl_ty) = rust_type_to_wgsl_uniform_type(&local.ty) {
                return wgsl_ty;
            }
        }
    }

    // Free function call whose return type is known from `scan.fns`: `<fn_name>(...)`
    if let Some(open) = base.find('(') {
        if base.ends_with(')') {
            let callee = base[..open].trim();
            if is_simple_ident(callee) {
                if let Some(fn_info) = scan
                    .fns
                    .iter()
                    .find(|f| f.name == callee && f.owner.is_none())
                {
                    if let Some((_, ret)) = fn_info.signature.split_once("->") {
                        if let Some(wgsl_ty) = rust_type_to_wgsl_uniform_type(ret) {
                            return wgsl_ty;
                        }
                    }
                }
            }
        }
    }

    "f32"
}

fn compact_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn classify_receiver_type(ty: &str) -> Option<String> {
    let clean = ty
        .trim()
        .trim_start_matches('&')
        .trim()
        .trim_start_matches("mut ")
        .trim();
    if clean.is_empty() {
        return None;
    }
    if (clean.starts_with("List<") || clean.starts_with("Vec<")) && clean.contains("dyn Thing") {
        return Some("ThingList".to_string());
    }
    if clean.starts_with("List<") || clean.starts_with("Vec<") || clean == "List" || clean == "Vec"
    {
        return Some("List".to_string());
    }
    let last_seg = clean.rsplit("::").next().unwrap_or(clean).trim();
    let canonical = match last_seg {
        "PixelShader" => return Some("PixelShader".to_string()),
        "RenderShader" => return Some("RenderShader".to_string()),
        "ComputeShader" => return Some("ComputeShader".to_string()),
        "Buffer" => return Some("Buffer".to_string()),
        "Texture" => return Some("Texture".to_string()),
        "Float" => return Some("Float".to_string()),
        "Float2" | "Vec2" => return Some("Float2".to_string()),
        "Float3" | "Vec3" => return Some("Float3".to_string()),
        "Float4" | "Vec4" => return Some("Float4".to_string()),
        "Matrix2" | "Float2x2" => return Some("Matrix2".to_string()),
        "Matrix3" | "Float3x3" => return Some("Matrix3".to_string()),
        "Matrix4" | "Float4x4" => return Some("Matrix4".to_string()),
        _ => last_seg,
    };
    // User struct name (PascalCase)
    let base = canonical.split('<').next().unwrap_or(canonical).trim();
    if base.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        && base.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Some(base.to_string());
    }
    None
}

fn infer_rust_expr_type(rhs: &str, fns: &[UserFnInfo]) -> Option<String> {
    let t = rhs.trim();
    if t.starts_with("PixelShader::") {
        return Some("PixelShader".to_string());
    }
    if t.starts_with("RenderShader::") {
        return Some("RenderShader".to_string());
    }
    if t.starts_with("ComputeShader::") {
        return Some("ComputeShader".to_string());
    }
    if t.starts_with("Buffer::") {
        return Some("Buffer".to_string());
    }
    if t.starts_with("list!") || t.starts_with("Vec::") || t.starts_with("vec!") {
        return Some("List<_>".to_string());
    }
    if let Some(wgsl_ty) = infer_constructor_wgsl_type(t) {
        let rust_ty = match wgsl_ty {
            "texture_2d<f32>" => "Texture",
            "vec2f" => "Float2",
            "vec3f" => "Float3",
            "vec4f" => "Float4",
            "mat2x2f" => "Matrix2",
            "mat3x3f" => "Matrix3",
            "mat4x4f" => "Matrix4",
            _ => "f32",
        };
        return Some(rust_ty.to_string());
    }
    if let Some(wgsl_ty) = infer_array_literal_wgsl_type(t) {
        let rust_ty = match wgsl_ty {
            "vec2f" => "[f32; 2]",
            "vec3f" => "[f32; 3]",
            "vec4f" => "[f32; 4]",
            _ => return None,
        };
        return Some(rust_ty.to_string());
    }
    if [".linear()", ".nearest()", ".repeat()", ".clamp()"]
        .iter()
        .any(|s| t.ends_with(s))
    {
        return Some("Texture".to_string());
    }
    if let Some(open) = t.find('(') {
        if t.ends_with(')') {
            let callee = t[..open].trim();
            if is_simple_ident(callee) {
                if let Some(fn_info) = fns.iter().find(|f| f.name == callee && f.owner.is_none()) {
                    if let Some((_, ret)) = fn_info.signature.split_once("->") {
                        let ret_ty = ret.trim();
                        if !ret_ty.is_empty() {
                            return Some(ret_ty.to_string());
                        }
                    }
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Completion query & doc lookup
// ---------------------------------------------------------------------------

/// Query completions at 0-based `cursor_char` in `code`.
///
/// Auto-triggers on:
/// - `::` (static / enum variants)
/// - `self.` or `<known_receiver>.`
/// - `u.` inside a `PixelShader::new(...)` WGSL string
/// - Identifier prefix of 2+ characters (Rust or WGSL)
///
/// When `manual` is true (`Ctrl+Space`), triggers even on 0–1 char prefixes.
pub fn query_completions(code: &str, cursor_char: usize, manual: bool) -> Option<CompletionQuery> {
    let cursor_byte = char_to_byte_index(code, cursor_char);
    let scan = scan_buffer(code);

    // 1. Inside a PixelShader::new(...) WGSL string?
    if let Some(block) = scan
        .wgsl_blocks
        .iter()
        .find(|b| cursor_byte >= b.content_start && cursor_byte <= b.content_end)
    {
        return query_wgsl_completions(cursor_byte, cursor_char, block, manual);
    }

    // 2. Suppress completion inside Rust comments or non-WGSL string literals
    if scan.rust_non_code_ranges.iter().any(|&(s, e)| {
        let is_line_comment = code.as_bytes().get(s..s + 2) == Some(b"//");
        if is_line_comment {
            cursor_byte > s && cursor_byte <= e
        } else {
            cursor_byte > s && cursor_byte < e
        }
    }) {
        return None;
    }

    query_rust_completions(code, cursor_byte, cursor_char, &scan, manual)
}

fn wgsl_static_item_applies_to_kind(item: &StaticCompletion, kind: WgslShaderKind) -> bool {
    match item.label {
        "canvas" | "shade" => kind == WgslShaderKind::Pixel,
        "vertex" | "fragment" | "Varyings" | "Vertex" => kind == WgslShaderKind::Render,
        "main" => kind == WgslShaderKind::Compute,
        _ => true,
    }
}

fn query_wgsl_completions(
    cursor_byte: usize,
    cursor_char: usize,
    block: &WgslShaderBlock,
    manual: bool,
) -> Option<CompletionQuery> {
    let rel_cursor = cursor_byte.saturating_sub(block.content_start);
    let wgsl_before = &block.wgsl_source[..rel_cursor.min(block.wgsl_source.len())];

    if is_inside_wgsl_comment(wgsl_before) {
        return None;
    }

    let (prefix_start_rel, prefix) = trailing_ident(wgsl_before);
    let before_prefix = &wgsl_before[..prefix_start_rel];
    let replace_start_char = cursor_char.saturating_sub(prefix.chars().count());

    // Check `u.<prefix>`
    if let Some(before_dot) = before_prefix.strip_suffix('.') {
        let (owner_start, owner) = trailing_ident(before_dot);
        let preceded_by_dot = before_dot[..owner_start].ends_with('.');
        if owner == "u" && !preceded_by_dot {
            let mut candidates: Vec<CompletionItem> = WGSL_UNIFORMS
                .iter()
                .map(CompletionItem::from_static)
                .collect();
            for (uname, uty) in &block.uniforms {
                if uty == "texture_2d<f32>" {
                    continue;
                }
                if !candidates.iter().any(|c| c.label == *uname) {
                    candidates.push(CompletionItem {
                        label: uname.clone(),
                        insert: uname.clone(),
                        kind: CompletionKind::Uniform,
                        signature: format!("u.{uname}: {uty}"),
                        doc: format!("Custom uniform declared with .uniform(\"{uname}\", ...)."),
                        details: format!(
                            "Custom uniform declared with .uniform(\"{uname}\", ...)."
                        ),
                        category: "Custom uniform".to_string(),
                    });
                }
            }
            let ranked = filter_and_rank(candidates, prefix);
            return Some(CompletionQuery {
                replace_start_char,
                replace_end_char: cursor_char,
                prefix: prefix.to_string(),
                items: ranked,
            });
        }
        // Other `.` access in WGSL (e.g. `uv.x`, `color.rgb`): stay quiet unless manual
        return None;
    }

    if !manual && prefix.len() < 2 {
        return None;
    }

    let mut candidates: Vec<CompletionItem> = WGSL_ITEMS
        .iter()
        .filter(|item| wgsl_static_item_applies_to_kind(item, block.kind))
        .map(CompletionItem::from_static)
        .collect();

    // Add bound storage buffers declared via `.buffer(name, &buf)` / `.buffer_read(name, &buf)`
    for (bname, elem_ty, writable) in &block.buffers {
        if !candidates.iter().any(|c| c.label == *bname) {
            let access = if *writable { "read_write" } else { "read" };
            let decl = if *writable { "buffer" } else { "buffer_read" };
            candidates.push(CompletionItem {
                label: bname.clone(),
                insert: bname.clone(),
                kind: CompletionKind::Uniform,
                signature: format!("var<storage, {access}> {bname}: array<{elem_ty}>"),
                doc: format!("Bound storage buffer declared with .{decl}(\"{bname}\", &buf)."),
                details: format!("Bound storage buffer declared with .{decl}(\"{bname}\", &buf)."),
                category: "Bound buffer".to_string(),
            });
        }
    }

    // Add bound texture & sampler bindings declared via `.uniform(name, &texture)`
    for (uname, uty) in &block.uniforms {
        if uty != "texture_2d<f32>" {
            continue;
        }
        if !candidates.iter().any(|c| c.label == *uname) {
            candidates.push(CompletionItem {
                label: uname.clone(),
                insert: uname.clone(),
                kind: CompletionKind::Uniform,
                signature: format!("var {uname}: texture_2d<f32>"),
                doc: format!("Bound texture declared with .uniform(\"{uname}\", &texture)."),
                details: format!("Bound texture declared with .uniform(\"{uname}\", &texture)."),
                category: "Bound texture".to_string(),
            });
        }
        let sampler = format!("{uname}_sampler");
        if !candidates.iter().any(|c| c.label == sampler) {
            candidates.push(CompletionItem {
                label: sampler.clone(),
                insert: sampler.clone(),
                kind: CompletionKind::Uniform,
                signature: format!("var {sampler}: sampler"),
                doc: format!("Sampler automatically created for texture \"{uname}\"."),
                details: format!("Sampler automatically created for texture \"{uname}\"."),
                category: "Bound texture".to_string(),
            });
        }
    }

    // Add bound compute textures declared via `.texture(name, &tex)` / `.texture_read(name, &tex)`
    for (tname, writable) in &block.textures {
        let method = if *writable { "texture" } else { "texture_read" };
        if !candidates.iter().any(|c| c.label == *tname) {
            candidates.push(CompletionItem {
                label: tname.clone(),
                insert: tname.clone(),
                kind: CompletionKind::Uniform,
                signature: format!("var {tname}: texture_2d<f32>"),
                doc: format!("Bound texture declared with .{method}(\"{tname}\", &texture)."),
                details: format!("Bound texture declared with .{method}(\"{tname}\", &texture)."),
                category: "Bound texture".to_string(),
            });
        }
        let sampler = format!("{tname}_sampler");
        if !candidates.iter().any(|c| c.label == sampler) {
            candidates.push(CompletionItem {
                label: sampler.clone(),
                insert: sampler.clone(),
                kind: CompletionKind::Uniform,
                signature: format!("var {sampler}: sampler"),
                doc: format!("Sampler automatically created for texture \"{tname}\"."),
                details: format!("Sampler automatically created for texture \"{tname}\"."),
                category: "Bound texture".to_string(),
            });
        }
        if *writable {
            let writer = format!("write_{tname}");
            if !candidates.iter().any(|c| c.label == writer) {
                candidates.push(CompletionItem {
                    label: writer.clone(),
                    insert: writer.clone(),
                    kind: CompletionKind::WgslFn,
                    signature: format!("fn {writer}(coord: vec2u, gray: f32, highlighted: bool)"),
                    doc: format!(
                        "Write a quantized 128-level grey + highlight pixel to \"{tname}\"."
                    ),
                    details: format!(
                        "Automatically generated for ComputeShader .texture(\"{tname}\", &tex)."
                    ),
                    category: "Bound texture".to_string(),
                });
            }
        }
    }

    // Add local WGSL `let` / `var` / `fn` names declared in this shader block
    for item in scan_wgsl_locals(&block.wgsl_source) {
        if !candidates.iter().any(|c| c.label == item.label) {
            candidates.push(item);
        }
    }

    let ranked = filter_and_rank(candidates, prefix);
    Some(CompletionQuery {
        replace_start_char,
        replace_end_char: cursor_char,
        prefix: prefix.to_string(),
        items: ranked,
    })
}

fn query_rust_completions(
    code: &str,
    cursor_byte: usize,
    cursor_char: usize,
    scan: &BufferScan,
    manual: bool,
) -> Option<CompletionQuery> {
    let before = &code[..cursor_byte];
    let (prefix_start_byte, prefix) = trailing_ident(before);
    let before_prefix = &before[..prefix_start_byte];
    let replace_start_char = cursor_char.saturating_sub(prefix.chars().count());

    // Case A: `Qualifier::<prefix>` (e.g. `HighlightColor::`, `PixelShader::n`)
    if let Some(before_colons) = before_prefix.strip_suffix("::") {
        let (_, qualifier) = trailing_ident(before_colons);
        if !qualifier.is_empty() {
            let mut candidates: Vec<CompletionItem> = RUST_PATH_ITEMS
                .iter()
                .filter(|sc| sc.owner == qualifier)
                .map(|sc| CompletionItem::from_static(&sc.item))
                .collect();
            for ue in &scan.enums {
                if ue.name == qualifier {
                    for v in &ue.variants {
                        if !candidates.iter().any(|c| c.label == *v) {
                            candidates.push(CompletionItem {
                                label: v.clone(),
                                insert: v.clone(),
                                kind: CompletionKind::Variant,
                                signature: format!("{qualifier}::{v}"),
                                doc: format!("Variant of {qualifier}."),
                                details: format!("Variant of {qualifier}."),
                                category: "Local enum".to_string(),
                            });
                        }
                    }
                }
            }
            let ranked = filter_and_rank(candidates, prefix);
            if !ranked.is_empty() {
                return Some(CompletionQuery {
                    replace_start_char,
                    replace_end_char: cursor_char,
                    prefix: prefix.to_string(),
                    items: ranked,
                });
            }
        }
        return None;
    }

    // Case B & C: `<receiver>.<prefix>` (avoid `..` range operator)
    if before_prefix.ends_with('.') && !before_prefix.ends_with("..") {
        let before_dot = &before_prefix[..before_prefix.len() - 1];
        let candidates = resolve_dot_members(before_dot, cursor_byte, scan);
        let ranked = filter_and_rank(candidates, prefix);
        if !ranked.is_empty() {
            return Some(CompletionQuery {
                replace_start_char,
                replace_end_char: cursor_char,
                prefix: prefix.to_string(),
                items: ranked,
            });
        }
        return None;
    }

    // Case D: Top-level Rust identifier
    if !manual && prefix.len() < 2 {
        return None;
    }

    let mut candidates: Vec<CompletionItem> =
        RUST_ITEMS.iter().map(CompletionItem::from_static).collect();

    // Buffer-local bindings, user functions, user structs, user enums
    for loc in &scan.locals {
        if !candidates.iter().any(|c| c.label == loc.name) {
            let sig = if loc.ty.is_empty() {
                format!("let {}", loc.name)
            } else {
                format!("let {}: {}", loc.name, loc.ty)
            };
            candidates.push(CompletionItem {
                label: loc.name.clone(),
                insert: loc.name.clone(),
                kind: CompletionKind::Var,
                signature: sig,
                doc: "Local variable in current sketch.".to_string(),
                details: "Local variable in current sketch.".to_string(),
                category: "Local".to_string(),
            });
        }
    }
    for f in &scan.fns {
        if f.owner.is_none() && !candidates.iter().any(|c| c.label == f.name) {
            candidates.push(CompletionItem {
                label: f.name.clone(),
                insert: f.name.clone(),
                kind: CompletionKind::Fn,
                signature: f.signature.clone(),
                doc: "Function defined in current sketch.".to_string(),
                details: f.signature.clone(),
                category: "Local fn".to_string(),
            });
        }
    }
    for st in &scan.structs {
        if !candidates.iter().any(|c| c.label == st.name) {
            candidates.push(CompletionItem {
                label: st.name.clone(),
                insert: st.name.clone(),
                kind: CompletionKind::Struct,
                signature: format!("struct {}", st.name),
                doc: "Struct defined in current sketch.".to_string(),
                details: format!("struct {}", st.name),
                category: "Local struct".to_string(),
            });
        }
    }
    for en in &scan.enums {
        if !candidates.iter().any(|c| c.label == en.name) {
            candidates.push(CompletionItem {
                label: en.name.clone(),
                insert: en.name.clone(),
                kind: CompletionKind::Enum,
                signature: format!("enum {}", en.name),
                doc: "Enum defined in current sketch.".to_string(),
                details: format!("enum {}", en.name),
                category: "Local enum".to_string(),
            });
        }
    }

    let ranked = filter_and_rank(candidates, prefix);
    Some(CompletionQuery {
        replace_start_char,
        replace_end_char: cursor_char,
        prefix: prefix.to_string(),
        items: ranked,
    })
}

fn resolve_dot_members(
    before_dot: &str,
    cursor_byte: usize,
    scan: &BufferScan,
) -> Vec<CompletionItem> {
    let trimmed = before_dot.trim_end();

    // Builder chaining right after `<Shader>::new(...)`, `Texture::...`, or builder methods
    if trimmed.ends_with(')') {
        let stmt_start = trimmed.rfind([';', '{']).map_or(0, |p| p + 1);
        let stmt = &trimmed[stmt_start..];
        let mut best: Option<(usize, &str)> = None;
        for (needle, recv) in [
            ("ComputeShader::new", "ComputeShader"),
            ("RenderShader::new", "RenderShader"),
            ("PixelShader::new", "PixelShader"),
            ("Texture::new", "Texture"),
            ("Texture::from_image", "Texture"),
            ("canvas_to_texture", "Texture"),
            ("Buffer::new", "Buffer"),
            ("Buffer::from_slice", "Buffer"),
        ] {
            if let Some(pos) = stmt.rfind(needle) {
                if best.is_none_or(|(bpos, _)| pos > bpos) {
                    best = Some((pos, recv));
                }
            }
        }
        if let Some((_, recv)) = best {
            return methods_for_receiver(recv, scan);
        }
        if stmt.contains(".buffer_read(")
            || stmt.contains(".texture(")
            || stmt.contains(".texture_read(")
        {
            return methods_for_receiver("ComputeShader", scan);
        }
        if stmt.contains(".highlight(") {
            return methods_for_receiver("RenderShader", scan);
        }
        if [".linear()", ".nearest()", ".repeat()", ".clamp()"]
            .iter()
            .any(|s| stmt.ends_with(s))
        {
            return methods_for_receiver("Texture", scan);
        }
        if stmt.contains(".uniform(") {
            return methods_for_receiver("PixelShader", scan);
        }
        return Vec::new();
    }

    let (ident_start, ident) = trailing_ident(trimmed);
    if ident.is_empty() {
        return Vec::new();
    }

    let before_ident = &trimmed[..ident_start];

    // `self.<prefix>` -> fields & methods of active struct
    if ident == "self" && !before_ident.ends_with('.') {
        return members_for_self(cursor_byte, scan);
    }

    // `self.<field>.<prefix>` -> resolve field's receiver type
    if let Some(before_self_dot) = before_ident.strip_suffix('.') {
        let (_, owner) = trailing_ident(before_self_dot);
        if owner == "self" {
            if let Some(field) = find_self_field(ident, cursor_byte, scan) {
                if let Some(recv) = &field.receiver_kind {
                    return methods_for_receiver(recv, scan);
                }
            }
            return Vec::new();
        }
    }

    // `<local>.<prefix>` -> resolve local binding's receiver type
    if let Some(loc) = scan.locals.iter().find(|l| l.name == ident) {
        if let Some(recv) = &loc.receiver_kind {
            return methods_for_receiver(recv, scan);
        }
    }

    Vec::new()
}

fn active_struct_name(cursor_byte: usize, scan: &BufferScan) -> Option<&str> {
    if let Some(imp) = scan
        .impl_spans
        .iter()
        .find(|s| cursor_byte >= s.start && cursor_byte <= s.end)
    {
        return Some(imp.target_struct.as_str());
    }
    if scan.structs.len() == 1 {
        return Some(scan.structs[0].name.as_str());
    }
    None
}

fn members_for_self(cursor_byte: usize, scan: &BufferScan) -> Vec<CompletionItem> {
    let mut out = Vec::new();
    let target = active_struct_name(cursor_byte, scan);
    for st in &scan.structs {
        if target.is_some() && target != Some(st.name.as_str()) {
            continue;
        }
        for f in &st.fields {
            out.push(CompletionItem {
                label: f.name.clone(),
                insert: f.name.clone(),
                kind: CompletionKind::Field,
                signature: format!("self.{}: {}", f.name, f.ty),
                doc: format!("Field `{}` on `{}`.", f.name, st.name),
                details: format!("Field `{}: {}` on `struct {}`.", f.name, f.ty, st.name),
                category: "Field".to_string(),
            });
        }
    }
    for f in &scan.fns {
        if let Some(owner) = &f.owner {
            if (target.is_none() || target == Some(owner.as_str()))
                && !out.iter().any(|c| c.label == f.name)
            {
                out.push(CompletionItem {
                    label: f.name.clone(),
                    insert: f.name.clone(),
                    kind: CompletionKind::Method,
                    signature: f.signature.clone(),
                    doc: format!("Method on `{owner}`."),
                    details: f.signature.clone(),
                    category: "Method".to_string(),
                });
            }
        }
    }
    out
}

fn find_self_field<'a>(
    field_name: &str,
    cursor_byte: usize,
    scan: &'a BufferScan,
) -> Option<&'a StructFieldInfo> {
    let target = active_struct_name(cursor_byte, scan);
    for st in &scan.structs {
        if target.is_some() && target != Some(st.name.as_str()) {
            continue;
        }
        if let Some(f) = st.fields.iter().find(|f| f.name == field_name) {
            return Some(f);
        }
    }
    for st in &scan.structs {
        if let Some(f) = st.fields.iter().find(|f| f.name == field_name) {
            return Some(f);
        }
    }
    None
}

fn methods_for_receiver(receiver: &str, scan: &BufferScan) -> Vec<CompletionItem> {
    let mut out = Vec::new();
    let owners: Vec<&str> = match receiver {
        "ThingList" => vec!["ThingList", "List"],
        other => vec![other],
    };
    for owner in owners {
        for sc in RUST_METHOD_ITEMS {
            if sc.owner == owner
                && !out
                    .iter()
                    .any(|c: &CompletionItem| c.label == sc.item.label)
            {
                out.push(CompletionItem::from_static(&sc.item));
            }
        }
    }
    // User struct fields + methods + Thing methods
    if let Some(st) = scan.structs.iter().find(|s| s.name == receiver) {
        for f in &st.fields {
            if !out.iter().any(|c| c.label == f.name) {
                out.push(CompletionItem {
                    label: f.name.clone(),
                    insert: f.name.clone(),
                    kind: CompletionKind::Field,
                    signature: format!("{}.{}: {}", st.name, f.name, f.ty),
                    doc: format!("Field `{}` on `{}`.", f.name, st.name),
                    details: format!("Field `{}: {}` on `struct {}`.", f.name, f.ty, st.name),
                    category: "Field".to_string(),
                });
            }
        }
    }
    for f in &scan.fns {
        if f.owner.as_deref() == Some(receiver) && !out.iter().any(|c| c.label == f.name) {
            out.push(CompletionItem {
                label: f.name.clone(),
                insert: f.name.clone(),
                kind: CompletionKind::Method,
                signature: f.signature.clone(),
                doc: format!("Method on `{receiver}`."),
                details: f.signature.clone(),
                category: "Method".to_string(),
            });
        }
    }
    if scan.thing_structs.contains(receiver) {
        for sc in RUST_METHOD_ITEMS {
            if sc.owner == "Thing" && !out.iter().any(|c| c.label == sc.item.label) {
                out.push(CompletionItem::from_static(&sc.item));
            }
        }
    }
    out
}

/// Look up documentation for the symbol at `cursor_char` (used for both hover and `F2`).
pub fn lookup_doc_at_cursor(code: &str, cursor_char: usize) -> Option<CompletionItem> {
    let cursor_byte = char_to_byte_index(code, cursor_char);
    let scan = scan_buffer(code);

    // Extract the full identifier spanning cursor_byte
    let (word_start, word_end) = ident_range_at(code, cursor_byte)?;
    let word = &code[word_start..word_end];
    let with_bang = if code.as_bytes().get(word_end) == Some(&b'!') {
        &code[word_start..word_end + 1]
    } else {
        word
    };

    // 1. Inside a WGSL shader block?
    if let Some(block) = scan
        .wgsl_blocks
        .iter()
        .find(|b| cursor_byte >= b.content_start && cursor_byte <= b.content_end)
    {
        let before = &code[block.content_start..word_start];
        if let Some(before_dot) = before.strip_suffix('.') {
            let (_, owner) = trailing_ident(before_dot);
            if owner == "u" {
                if let Some(u) = WGSL_UNIFORMS.iter().find(|u| u.label == word) {
                    return Some(CompletionItem::from_static(u));
                }
                if let Some((uname, uty)) = block
                    .uniforms
                    .iter()
                    .find(|(n, ty)| n == word && ty != "texture_2d<f32>")
                {
                    return Some(CompletionItem {
                        label: uname.clone(),
                        insert: uname.clone(),
                        kind: CompletionKind::Uniform,
                        signature: format!("u.{uname}: {uty}"),
                        doc: format!("Custom uniform declared with .uniform(\"{uname}\", ...)."),
                        details: format!(
                            "Custom uniform declared with .uniform(\"{uname}\", ...)."
                        ),
                        category: "Custom uniform".to_string(),
                    });
                }
            }
        }
        for (bname, elem_ty, writable) in &block.buffers {
            if bname == word {
                let access = if *writable { "read_write" } else { "read" };
                let decl = if *writable { "buffer" } else { "buffer_read" };
                return Some(CompletionItem {
                    label: bname.clone(),
                    insert: bname.clone(),
                    kind: CompletionKind::Uniform,
                    signature: format!("var<storage, {access}> {bname}: array<{elem_ty}>"),
                    doc: format!("Bound storage buffer declared with .{decl}(\"{bname}\", &buf)."),
                    details: format!(
                        "Bound storage buffer declared with .{decl}(\"{bname}\", &buf)."
                    ),
                    category: "Bound buffer".to_string(),
                });
            }
        }
        for (uname, uty) in &block.uniforms {
            if uty != "texture_2d<f32>" {
                continue;
            }
            if uname == word {
                return Some(CompletionItem {
                    label: uname.clone(),
                    insert: uname.clone(),
                    kind: CompletionKind::Uniform,
                    signature: format!("var {uname}: texture_2d<f32>"),
                    doc: format!("Bound texture declared with .uniform(\"{uname}\", &texture)."),
                    details: format!(
                        "Bound texture declared with .uniform(\"{uname}\", &texture)."
                    ),
                    category: "Bound texture".to_string(),
                });
            }
            let sampler = format!("{uname}_sampler");
            if sampler == word {
                return Some(CompletionItem {
                    label: sampler.clone(),
                    insert: sampler.clone(),
                    kind: CompletionKind::Uniform,
                    signature: format!("var {sampler}: sampler"),
                    doc: format!("Sampler automatically created for texture \"{uname}\"."),
                    details: format!("Sampler automatically created for texture \"{uname}\"."),
                    category: "Bound texture".to_string(),
                });
            }
        }
        for (tname, writable) in &block.textures {
            let method = if *writable { "texture" } else { "texture_read" };
            if tname == word {
                return Some(CompletionItem {
                    label: tname.clone(),
                    insert: tname.clone(),
                    kind: CompletionKind::Uniform,
                    signature: format!("var {tname}: texture_2d<f32>"),
                    doc: format!("Bound texture declared with .{method}(\"{tname}\", &texture)."),
                    details: format!(
                        "Bound texture declared with .{method}(\"{tname}\", &texture)."
                    ),
                    category: "Bound texture".to_string(),
                });
            }
            let sampler = format!("{tname}_sampler");
            if sampler == word {
                return Some(CompletionItem {
                    label: sampler.clone(),
                    insert: sampler.clone(),
                    kind: CompletionKind::Uniform,
                    signature: format!("var {sampler}: sampler"),
                    doc: format!("Sampler automatically created for texture \"{tname}\"."),
                    details: format!("Sampler automatically created for texture \"{tname}\"."),
                    category: "Bound texture".to_string(),
                });
            }
            if *writable && format!("write_{tname}") == word {
                let writer = format!("write_{tname}");
                return Some(CompletionItem {
                    label: writer.clone(),
                    insert: writer.clone(),
                    kind: CompletionKind::WgslFn,
                    signature: format!("fn {writer}(coord: vec2u, gray: f32, highlighted: bool)"),
                    doc: format!(
                        "Write a quantized 128-level grey + highlight pixel to \"{tname}\"."
                    ),
                    details: format!(
                        "Automatically generated for ComputeShader .texture(\"{tname}\", &tex)."
                    ),
                    category: "Bound texture".to_string(),
                });
            }
        }
        if let Some(item) = WGSL_ITEMS.iter().find(|w| w.label == word) {
            return Some(CompletionItem::from_static(item));
        }
        return None;
    }

    // 2. Rust `Qualifier::Item`
    let before = &code[..word_start];
    if let Some(before_colons) = before.strip_suffix("::") {
        let (_, qualifier) = trailing_ident(before_colons);
        if let Some(sc) = RUST_PATH_ITEMS
            .iter()
            .find(|sc| sc.owner == qualifier && sc.item.label == word)
        {
            return Some(CompletionItem::from_static(&sc.item));
        }
    }

    // 3. Rust `.member`
    if before.ends_with('.') && !before.ends_with("..") {
        let before_dot = &before[..before.len() - 1];
        let members = resolve_dot_members(before_dot, cursor_byte, &scan);
        if let Some(found) = members.into_iter().find(|m| m.label == word) {
            return Some(found);
        }
        // Fall back to any known static method with this name
        if let Some(sc) = RUST_METHOD_ITEMS.iter().find(|sc| sc.item.label == word) {
            return Some(CompletionItem::from_static(&sc.item));
        }
    }

    // 4. Rust prelude / keyword / macro
    if let Some(item) = RUST_ITEMS
        .iter()
        .find(|r| r.label == with_bang || r.label == word)
    {
        return Some(CompletionItem::from_static(item));
    }

    // 5. Buffer-local struct / enum / fn / let
    if let Some(loc) = scan.locals.iter().find(|l| l.name == word) {
        let sig = if loc.ty.is_empty() {
            format!("let {}", loc.name)
        } else {
            format!("let {}: {}", loc.name, loc.ty)
        };
        return Some(CompletionItem {
            label: loc.name.clone(),
            insert: loc.name.clone(),
            kind: CompletionKind::Var,
            signature: sig.clone(),
            doc: "Local variable in current sketch.".to_string(),
            details: sig,
            category: "Local".to_string(),
        });
    }
    if let Some(f) = scan.fns.iter().find(|f| f.name == word) {
        return Some(CompletionItem {
            label: f.name.clone(),
            insert: f.name.clone(),
            kind: CompletionKind::Fn,
            signature: f.signature.clone(),
            doc: "Function defined in current sketch.".to_string(),
            details: f.signature.clone(),
            category: "Local fn".to_string(),
        });
    }

    None
}

fn ident_range_at(code: &str, byte_pos: usize) -> Option<(usize, usize)> {
    let bytes = code.as_bytes();
    let len = bytes.len();
    if len == 0 {
        return None;
    }
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut pos = byte_pos.min(len);
    if pos == len || !is_ident(bytes[pos]) {
        if pos > 0 && is_ident(bytes[pos - 1]) {
            pos -= 1;
        } else {
            return None;
        }
    }
    let mut start = pos;
    while start > 0 && is_ident(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = pos + 1;
    while end < len && is_ident(bytes[end]) {
        end += 1;
    }
    if bytes[start].is_ascii_digit() {
        return None;
    }
    Some((start, end))
}

fn trailing_ident(s: &str) -> (usize, &str) {
    let bytes = s.as_bytes();
    let mut start = bytes.len();
    while start > 0 && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_') {
        start -= 1;
    }
    // Don't treat a numeric literal like `12` as an identifier prefix
    if start < bytes.len() && bytes[start].is_ascii_digit() {
        return (bytes.len(), "");
    }
    (start, &s[start..])
}

fn is_inside_wgsl_comment(wgsl_before: &str) -> bool {
    let bytes = wgsl_before.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut block_depth = 0usize;
    while i < len {
        if block_depth > 0 {
            if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth += 1;
                i += 2;
            } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
        } else if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            if i == len {
                return true;
            }
        } else if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            block_depth = 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    block_depth > 0
}

fn scan_wgsl_locals(wgsl: &str) -> Vec<CompletionItem> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for line in wgsl.lines() {
        let t = line.trim();
        if t.starts_with("//") {
            continue;
        }
        if let Some(rest) = t.strip_prefix("let ").or_else(|| t.strip_prefix("var ")) {
            let name: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() && seen.insert(name.clone()) {
                out.push(CompletionItem {
                    label: name.clone(),
                    insert: name,
                    kind: CompletionKind::Var,
                    signature: t.trim_end_matches(';').to_string(),
                    doc: "Local WGSL binding in this shader.".to_string(),
                    details: t.to_string(),
                    category: "WGSL local".to_string(),
                });
            }
        } else if let Some(rest) = t.strip_prefix("fn ") {
            let name: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty()
                && !matches!(name.as_str(), "shade" | "vertex" | "fragment" | "main")
                && seen.insert(name.clone())
            {
                let sig = t.trim_end_matches('{').trim().to_string();
                out.push(CompletionItem {
                    label: name.clone(),
                    insert: name,
                    kind: CompletionKind::WgslFn,
                    signature: sig.clone(),
                    doc: "Helper function defined in this shader.".to_string(),
                    details: sig,
                    category: "WGSL local".to_string(),
                });
            }
        }
    }
    out
}

fn filter_and_rank(candidates: Vec<CompletionItem>, prefix: &str) -> Vec<CompletionItem> {
    let prefix_lower = prefix.to_ascii_lowercase();
    let mut scored: Vec<(u8, u8, CompletionItem)> = Vec::new();

    for item in candidates {
        let label = item.label.as_str();
        let label_lower = label.to_ascii_lowercase();
        let match_tier = if prefix.is_empty() || label.starts_with(prefix) {
            0
        } else if label_lower.starts_with(&prefix_lower) {
            1
        } else if matches_word_initials(&label_lower, &prefix_lower) {
            2
        } else if prefix.len() >= 2 && label_lower.contains(&prefix_lower) {
            3
        } else {
            continue;
        };

        let kind_tier = match item.kind {
            CompletionKind::Field | CompletionKind::Uniform | CompletionKind::Variant => 0,
            CompletionKind::Snippet
            | CompletionKind::Fn
            | CompletionKind::Method
            | CompletionKind::WgslFn => 1,
            CompletionKind::Enum
            | CompletionKind::Struct
            | CompletionKind::Trait
            | CompletionKind::Type
            | CompletionKind::Macro
            | CompletionKind::Const => 2,
            CompletionKind::Var => 3,
            CompletionKind::WgslType | CompletionKind::WgslBuiltin => 4,
            CompletionKind::Keyword => 5,
        };
        scored.push((match_tier, kind_tier, item));
    }

    scored.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.label.cmp(&b.2.label))
    });
    scored.truncate(MAX_COMPLETION_ITEMS);
    scored.into_iter().map(|(_, _, item)| item).collect()
}

fn matches_word_initials(label_lower: &str, prefix_lower: &str) -> bool {
    if prefix_lower.len() < 2 {
        return false;
    }
    let initials: String = label_lower
        .split('_')
        .filter_map(|part| part.chars().next())
        .collect();
    initials.starts_with(prefix_lower)
}

pub fn char_to_byte_index(s: &str, char_idx: usize) -> usize {
    if char_idx == 0 {
        return 0;
    }
    s.char_indices()
        .nth(char_idx)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

// ---------------------------------------------------------------------------
// Monochrome egui completion & doc popups
// ---------------------------------------------------------------------------

/// Renders the monochrome autocomplete popup anchored near `anchor_rect` (caret rect
/// in screen coordinates). Returns `Some(index)` if the user clicked a row.
pub fn show_completion_popup(
    ctx: &egui::Context,
    area_id: egui::Id,
    state: &mut AutocompleteState,
    anchor_rect: Rect,
    palette: MonoPalette,
) -> Option<usize> {
    if !state.is_open() {
        return None;
    }

    let popup_width = 460.0_f32.min((ctx.content_rect().width() - 24.0).max(240.0));
    let row_h = 18.0;
    let list_h = (state.items.len().min(VISIBLE_POPUP_ROWS) as f32 * row_h).max(row_h);
    let est_h = list_h + 52.0;

    let screen = ctx.content_rect();
    let x = anchor_rect
        .left()
        .min(screen.right() - popup_width - 8.0)
        .max(screen.left() + 4.0);
    let y = if anchor_rect.bottom() + est_h + 6.0 <= screen.bottom() {
        anchor_rect.bottom() + 2.0
    } else {
        (anchor_rect.top() - est_h - 2.0).max(screen.top() + 4.0)
    };

    let mut clicked_idx: Option<usize> = None;
    let frame = egui::Frame::NONE
        .fill(palette.bg)
        .stroke(palette.strong_rule())
        .inner_margin(Margin::same(4));

    egui::Area::new(area_id)
        .order(Order::Foreground)
        .fixed_pos(Pos2::new(x, y))
        .interactable(true)
        .show(ctx, |ui| {
            frame.show(ui, |ui| {
                ui.set_width(popup_width);
                ScrollArea::vertical()
                    .id_salt("hipparchia_completion_scroll")
                    .max_height(list_h + 4.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        for (idx, item) in state.items.iter().enumerate() {
                            let is_sel = idx == state.selected;
                            let (bg, fg, sig_fg) = if is_sel {
                                (palette.fg, palette.bg, palette.bg)
                            } else {
                                (palette.bg, palette.fg, palette.muted)
                            };
                            let row_frame = egui::Frame::NONE
                                .fill(bg)
                                .inner_margin(Margin::symmetric(4, 1));
                            let resp = row_frame
                                .show(ui, |ui| {
                                    ui.set_min_width(popup_width - 8.0);
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!("[{:^5}]", item.kind.badge()))
                                                .size(SMALL_FONT_SIZE)
                                                .color(sig_fg),
                                        );
                                        ui.label(
                                            RichText::new(&item.label).size(FONT_SIZE).color(fg),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                let short_sig = truncate_chars(&item.signature, 34);
                                                ui.label(
                                                    RichText::new(short_sig)
                                                        .size(SMALL_FONT_SIZE)
                                                        .color(sig_fg),
                                                );
                                            },
                                        );
                                    });
                                })
                                .response
                                .interact(Sense::click());
                            if is_sel {
                                resp.scroll_to_me(None);
                            }
                            if resp.clicked() {
                                clicked_idx = Some(idx);
                            }
                        }
                    });

                if let Some(sel) = state.items.get(state.selected) {
                    ui.add_space(3.0);
                    thin_hrule(ui, palette);
                    ui.add_space(3.0);
                    ui.label(
                        RichText::new(&sel.signature)
                            .size(SMALL_FONT_SIZE)
                            .color(palette.fg),
                    );
                    if !sel.doc.is_empty() {
                        ui.label(
                            RichText::new(&sel.doc)
                                .size(SMALL_FONT_SIZE)
                                .color(palette.muted),
                        );
                    }
                }
            });
        });

    clicked_idx
}

/// Renders the monochrome documentation popup (`F2` or hover) anchored near `anchor_rect`.
pub fn show_doc_popup(
    ctx: &egui::Context,
    area_id: egui::Id,
    item: &CompletionItem,
    anchor_rect: Rect,
    palette: MonoPalette,
) {
    let popup_width = 440.0_f32.min((ctx.content_rect().width() - 24.0).max(240.0));
    let screen = ctx.content_rect();
    let x = anchor_rect
        .left()
        .min(screen.right() - popup_width - 8.0)
        .max(screen.left() + 4.0);
    let y = if anchor_rect.bottom() + 120.0 <= screen.bottom() {
        anchor_rect.bottom() + 4.0
    } else {
        (anchor_rect.top() - 110.0).max(screen.top() + 4.0)
    };

    let frame = egui::Frame::NONE
        .fill(palette.bg)
        .stroke(palette.strong_rule())
        .inner_margin(Margin::same(6));

    egui::Area::new(area_id)
        .order(Order::Tooltip)
        .fixed_pos(Pos2::new(x, y))
        .interactable(false)
        .show(ctx, |ui| {
            frame.show(ui, |ui| {
                ui.set_max_width(popup_width);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("[{}]", item.category))
                            .size(SMALL_FONT_SIZE)
                            .color(palette.muted),
                    );
                    ui.label(
                        RichText::new(&item.signature)
                            .size(FONT_SIZE)
                            .color(palette.fg),
                    );
                });
                let body = if !item.details.is_empty() {
                    &item.details
                } else {
                    &item.doc
                };
                if !body.is_empty() {
                    ui.add_space(3.0);
                    thin_hrule(ui, palette);
                    ui.add_space(3.0);
                    ui.label(RichText::new(body).size(SMALL_FONT_SIZE).color(palette.fg));
                }
            });
        });
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

/// Helper to create a zero-area anchor rect at a pointer position.
pub fn point_anchor_rect(pos: Pos2) -> Rect {
    Rect::from_min_size(pos, Vec2::new(1.0, 16.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hipparchia_core::shader::BUILTIN_HELPER_NAMES;

    #[test]
    fn catalogue_contains_all_wgsl_helpers_uniforms_and_key_rust_symbols() {
        // All 69 built-in WGSL helpers from hipparchia-core::shader::BUILTIN_HELPER_NAMES
        for &helper in BUILTIN_HELPER_NAMES {
            assert!(
                WGSL_ITEMS.iter().any(|w| w.label == helper),
                "WGSL catalogue missing built-in helper `{helper}`"
            );
        }
        assert!(WGSL_ITEMS
            .iter()
            .any(|w| w.label == "shade" && w.kind == CompletionKind::Snippet));

        // All 6 built-in u.* uniforms
        for u in [
            "resolution",
            "mouse",
            "time",
            "frame",
            "mouse_pressed",
            "progress",
        ] {
            assert!(
                WGSL_UNIFORMS.iter().any(|item| item.label == u),
                "WGSL uniform catalogue missing `u.{u}`"
            );
        }

        // Spot-check Rust prelude functions, enums, variants, macros, methods
        for sym in [
            "rect",
            "fill",
            "background",
            "dither",
            "dither_for",
            "dither_for_reset",
            "dither_offset",
            "no_dither_for",
            "draw_shader",
            "PixelShader",
            "List",
            "list!",
            "sketch!",
            "MAX_SIZE",
        ] {
            assert!(
                RUST_ITEMS.iter().any(|r| r.label == sym),
                "Rust catalogue missing `{sym}`"
            );
        }
        assert!(RUST_PATH_ITEMS
            .iter()
            .any(|p| p.owner == "HighlightColor" && p.item.label == "Red"));
        assert!(RUST_PATH_ITEMS
            .iter()
            .any(|p| p.owner == "DitherAlgorithm" && p.item.label == "Floyd"));
        assert!(RUST_PATH_ITEMS
            .iter()
            .any(|p| p.owner == "DitherAlgorithm" && p.item.label == "BlueNoise"));
        assert!(RUST_PATH_ITEMS
            .iter()
            .any(|p| p.owner == "PixelShader" && p.item.label == "new"));
        assert!(RUST_METHOD_ITEMS
            .iter()
            .any(|m| m.owner == "List" && m.item.label == "add"));
        assert!(RUST_METHOD_ITEMS
            .iter()
            .any(|m| m.owner == "List" && m.item.label == "remove_where"));
        assert!(RUST_METHOD_ITEMS
            .iter()
            .any(|m| m.owner == "ThingList" && m.item.label == "add_thing"));
        assert!(RUST_METHOD_ITEMS
            .iter()
            .any(|m| m.owner == "PixelShader" && m.item.label == "uniform"));
        assert!(RUST_METHOD_ITEMS
            .iter()
            .any(|m| m.owner == "PixelShader" && m.item.label == "set"));
    }

    #[test]
    fn scanner_handles_self_dot_list_methods_enum_paths_and_wgsl_u_dot() {
        let code = r##"
use hipparchia::prelude::*;

#[derive(Default)]
struct Demo {
    drops: List<f32>,
    shader: PixelShader,
}

impl Sketch for Demo {
    fn setup(&mut self) {
        self.shader = PixelShader::new(r#"
            fn shade(uv: vec2f, color: vec4f) -> vec4f {
                let n = fbm_
                let k = u.
                return color;
            }
        "#).uniform("strength", 0.06).uniform("center", [0.5, 0.5]);
        self.
        self.drops.
        self.shader.
        highlight(HighlightColor::);
    }
}
"##;
        // 1. `self.` -> drops, shader
        let self_pos = code.find("self.\n").unwrap() + "self.".len();
        let self_char = code[..self_pos].chars().count();
        let q_self = query_completions(code, self_char, false).expect("self. completions");
        assert!(q_self.items.iter().any(|i| i.label == "drops"));
        assert!(q_self.items.iter().any(|i| i.label == "shader"));

        // 2. `self.drops.` -> ListExt + Vec methods
        let drops_pos = code.find("self.drops.").unwrap() + "self.drops.".len();
        let drops_char = code[..drops_pos].chars().count();
        let q_drops = query_completions(code, drops_char, false).expect("self.drops. completions");
        assert!(q_drops.items.iter().any(|i| i.label == "add"));
        assert!(q_drops.items.iter().any(|i| i.label == "random_item"));
        assert!(q_drops.items.iter().any(|i| i.label == "len"));

        // 3. `self.shader.` -> uniform, set
        let sh_pos = code.find("self.shader.").unwrap() + "self.shader.".len();
        let sh_char = code[..sh_pos].chars().count();
        let q_sh = query_completions(code, sh_char, false).expect("self.shader. completions");
        assert!(q_sh.items.iter().any(|i| i.label == "uniform"));
        assert!(q_sh.items.iter().any(|i| i.label == "set"));

        // 4. `HighlightColor::` -> Red, Green, Blue, ...
        let hc_pos = code.find("HighlightColor::").unwrap() + "HighlightColor::".len();
        let hc_char = code[..hc_pos].chars().count();
        let q_hc = query_completions(code, hc_char, false).expect("HighlightColor:: completions");
        assert!(q_hc.items.iter().any(|i| i.label == "Red"));
        assert!(q_hc.items.iter().any(|i| i.label == "Cyan"));

        // 5. Inside WGSL raw string: `fbm_` -> fbm_loop2d
        let fbm_pos = code.find("fbm_").unwrap() + "fbm_".len();
        let fbm_char = code[..fbm_pos].chars().count();
        let q_fbm = query_completions(code, fbm_char, false).expect("WGSL fbm_ completions");
        assert!(q_fbm.items.iter().any(|i| i.label == "fbm_loop2d"));
        // Must not suggest Rust prelude functions inside WGSL
        assert!(!q_fbm.items.iter().any(|i| i.label == "background"));

        // 6. Inside WGSL raw string: `u.` -> 6 built-ins + custom `strength` and `center`
        let u_pos = code.find("u.\n").unwrap() + "u.".len();
        let u_char = code[..u_pos].chars().count();
        let q_u = query_completions(code, u_char, false).expect("WGSL u. completions");
        assert!(q_u.items.iter().any(|i| i.label == "resolution"));
        assert!(q_u.items.iter().any(|i| i.label == "progress"));
        assert!(q_u
            .items
            .iter()
            .any(|i| i.label == "strength" && i.signature == "u.strength: f32"));
        assert!(q_u
            .items
            .iter()
            .any(|i| i.label == "center" && i.signature == "u.center: vec2f"));
    }

    #[test]
    fn suppresses_completions_inside_comments_and_regular_strings() {
        let code = "// rect\nlet s = \"back\";\n";
        let comment_pos = code.find("rect").unwrap() + 4;
        assert!(query_completions(code, comment_pos, false).is_none());

        let str_pos = code.find("back").unwrap() + 4;
        assert!(query_completions(code, str_pos, false).is_none());
    }

    #[test]
    fn popup_state_machine_navigates_accepts_and_never_steals_when_closed() {
        let mut code = "fn draw() {\n    re\n}\n".to_string();
        let cursor = code.find("re\n").unwrap() + 2;
        let mut state = AutocompleteState::default();

        // When closed, accept does nothing
        assert!(!state.is_open());
        assert_eq!(state.accept(&mut code, None), None);

        // Typing 2-char prefix opens popup
        state.update_on_edit(&code, cursor);
        assert!(state.is_open());
        assert!(state.items.iter().any(|i| i.label == "rect"));

        // Navigate down & up wraps cleanly
        let count = state.items.len();
        state.select_prev();
        assert_eq!(state.selected, count - 1);
        state.select_next();
        assert_eq!(state.selected, 0);

        // Accept `rect`
        let rect_idx = state.items.iter().position(|i| i.label == "rect").unwrap();
        let new_cursor = state.accept(&mut code, Some(rect_idx)).unwrap();
        assert!(!state.is_open());
        assert!(code.contains("    rect\n"));
        assert_eq!(new_cursor, cursor - 2 + "rect".len());
    }

    #[test]
    fn doc_lookup_finds_rust_wgsl_enum_and_uniform_docs() {
        let code = r##"
fn setup(&mut self) {
    highlight(HighlightColor::Green);
    rect(0.0, 0.0, 10.0, 10.0);
    self.shader = PixelShader::new(r#"
        fn shade(uv: vec2f, color: vec4f) -> vec4f {
            let n = simplex2d(uv * 4.0) + u.progress + u.gain;
            return vec4f(vec3f(n), 1.0);
        }
    "#).uniform("gain", 0.5);
}
"##;
        let doc_at = |needle: &str| {
            let pos = code.find(needle).unwrap() + 1;
            lookup_doc_at_cursor(code, code[..pos].chars().count())
        };

        let d_rect = doc_at("rect(").expect("rect doc");
        assert_eq!(d_rect.label, "rect");
        assert!(d_rect.signature.contains("fn rect("));
        assert!(d_rect.details.contains("Arguments:"));

        let d_green = doc_at("Green").expect("HighlightColor::Green doc");
        assert_eq!(d_green.signature, "HighlightColor::Green");

        let d_simplex = doc_at("simplex2d").expect("simplex2d doc");
        assert!(d_simplex.signature.contains("fn simplex2d("));

        let d_prog = doc_at("progress").expect("u.progress doc");
        assert_eq!(d_prog.signature, "u.progress: f32");

        let d_gain = doc_at("gain;").expect("u.gain doc");
        assert_eq!(d_gain.signature, "u.gain: f32");
    }

    #[test]
    fn live_wgsl_validation_maps_errors_to_exact_rust_lines_and_handles_custom_uniforms() {
        let valid = r##"
use hipparchia::prelude::*;
fn setup() {
    let _s = PixelShader::new(r#"
        fn shade(uv: vec2f, color: vec4f) -> vec4f {
            return vec4f(color.rgb * u.gain, 1.0);
        }
    "#).uniform("gain", 0.5);
}
"##;
        assert!(validate_wgsl_blocks(valid).is_empty());

        let broken = concat!(
            "use hipparchia::prelude::*;\n",                          // line 1
            "fn setup() {\n",                                         // line 2
            "    let _s = PixelShader::new(r#\"\n",                   // line 3
            "        fn shade(uv: vec2f, color: vec4f) -> vec4f {\n", // line 4
            "            return unknown_ident;\n",                    // line 5
            "        }\n",                                            // line 6
            "    \"#);\n",                                            // line 7
            "}\n",                                                    // line 8
        );
        let diags = validate_wgsl_blocks(broken);
        assert_eq!(diags.len(), 1, "expected 1 WGSL diagnostic, got {diags:?}");
        assert_eq!(diags[0].code.as_deref(), Some("WGSL"));
        assert_eq!(diags[0].line_start, 5, "error should map to Rust line 5");
        assert_eq!(
            diags[0].column_start, 20,
            "error should point at `unknown_ident`"
        );
        assert!(diags[0].column_end > diags[0].column_start);

        // Single-line raw string error column offset
        let single_line = "let _s = PixelShader::new(r#\"fn shade(uv: vec2f, color: vec4f) -> vec4f { return nope; }\"#);\n";
        let s_diags = validate_wgsl_blocks(single_line);
        assert_eq!(s_diags.len(), 1);
        assert_eq!(s_diags[0].line_start, 1);
        let expected_col = single_line.find("nope").unwrap() + 1;
        assert_eq!(s_diags[0].column_start, expected_col);
    }

    #[test]
    fn live_wgsl_validation_accepts_feedback_trails_texture_uniforms_and_catches_typos() {
        // Real examples including feedback_trails (PixelShader + texture uniform + ComputeShader)
        for (name, src) in [
            (
                "feedback_trails.rs",
                include_str!("../../../examples/feedback_trails.rs"),
            ),
            (
                "pixel_shader.rs",
                include_str!("../../../examples/pixel_shader.rs"),
            ),
            (
                "render_shader.rs",
                include_str!("../../../examples/render_shader.rs"),
            ),
            (
                "compute_particles.rs",
                include_str!("../../../examples/compute_particles.rs"),
            ),
            (
                "spinning_cube.rs",
                include_str!("../../../examples/spinning_cube.rs"),
            ),
        ] {
            let diags = validate_wgsl_blocks(src);
            assert!(
                diags.is_empty(),
                "{name} must produce zero WGSL diagnostics, got: {diags:#?}"
            );
        }

        // Local Texture bindings, modifier chains, .add_uniform, vec3f, and Matrix4 uniforms
        let various_uniforms = r##"
use hipparchia::prelude::*;

#[derive(Default)]
struct MultiBind {
    tex_field: Texture,
    proj: Matrix4,
    shader: PixelShader,
}

impl Sketch for MultiBind {
    fn setup(&mut self) {
        self.tex_field = Texture::new(64, 64);
        let snap = canvas_to_texture();
        let tint = Float3::new(1.0, 0.8, 0.6);
        self.shader = PixelShader::new(r#"
            fn shade(uv: vec2f, color: vec4f) -> vec4f {
                let a = tex_sample(field_tex, field_tex_sampler, uv);
                let b = tex_sample(snap_tex, snap_tex_sampler, uv);
                let c = tex_sample(direct_tex, direct_tex_sampler, uv);
                let d = tex_sample(late_tex, late_tex_sampler, uv);
                let v = (u.proj * vec4f(u.tint + u.arr3, 1.0)).xyz;
                let g = clamp(tex_gray(a) + tex_gray(b) + tex_gray(c) + tex_gray(d) + v.x, 0.0, 1.0);
                return vec4f(vec3f(g), 1.0);
            }
        "#)
        .uniform("field_tex", &self.tex_field.linear().repeat())
        .uniform("snap_tex", &snap)
        .uniform("direct_tex", &Texture::from_image("img.png"))
        .uniform("proj", self.proj)
        .uniform("tint", tint)
        .uniform("arr3", [0.1, 0.2, 0.3]);
        self.shader.add_uniform("late_tex", &self.tex_field);
    }
}
"##;
        let multi_diags = validate_wgsl_blocks(various_uniforms);
        assert!(
            multi_diags.is_empty(),
            "valid texture/vec3/mat4 uniforms must produce zero diagnostics, got: {multi_diags:#?}"
        );

        // Real typo in a texture-bound PixelShader must still report exact line & column
        let with_typo = concat!(
            "use hipparchia::prelude::*;\n",                            // line 1
            "#[derive(Default)]\n",                                     // line 2
            "struct S { prev_canvas: Texture, shader: PixelShader }\n", // line 3
            "impl Sketch for S {\n",                                    // line 4
            "    fn setup(&mut self) {\n",                              // line 5
            "        self.prev_canvas = canvas_to_texture();\n",        // line 6
            "        self.shader = PixelShader::new(r#\"\n",            // line 7
            "            fn shade(uv: vec2f, color: vec4f) -> vec4f {\n", // line 8
            "                let p = tex_sample(prev_typo, prev_sampler, uv);\n", // line 9
            "                return p;\n",                              // line 10
            "            }\n",                                          // line 11
            "        \"#).uniform(\"prev\", &self.prev_canvas);\n",     // line 12
            "    }\n",                                                  // line 13
            "}\n",                                                      // line 14
        );
        let typo_diags = validate_wgsl_blocks(with_typo);
        assert_eq!(
            typo_diags.len(),
            1,
            "expected 1 typo error, got: {typo_diags:#?}"
        );
        assert_eq!(typo_diags[0].code.as_deref(), Some("WGSL"));
        assert_eq!(typo_diags[0].line_start, 9);
        let expected_col = with_typo.lines().nth(8).unwrap().find("prev_typo").unwrap() + 1;
        assert_eq!(typo_diags[0].column_start, expected_col);
        assert!(
            typo_diags[0].message.contains("prev_typo"),
            "expected error mentioning prev_typo, got: {}",
            typo_diags[0].message
        );

        // Texture uniforms are bound at top-level WGSL scope, not as `u.<name>`
        let comp_code = r##"
use hipparchia::prelude::*;
#[derive(Default)]
struct S { prev_canvas: Texture, shader: PixelShader }
impl Sketch for S {
    fn setup(&mut self) {
        self.shader = PixelShader::new(r#"
            fn shade(uv: vec2f, color: vec4f) -> vec4f {
                let a = u.
                let b = prev
                return color;
            }
        "#)
        .uniform("gain", 0.5)
        .uniform("prev", &self.prev_canvas);
    }
}
"##;
        let u_pos = comp_code.find("u.").unwrap() + 2;
        let u_char = comp_code[..u_pos].chars().count();
        let q_u = query_completions(comp_code, u_char, true).expect("u. completions");
        assert!(q_u.items.iter().any(|i| i.label == "gain"));
        assert!(
            !q_u.items.iter().any(|i| i.label == "prev"),
            "texture uniform must not be suggested as u.prev"
        );

        let prev_pos = comp_code.find("let b = prev").unwrap() + "let b = prev".len();
        let prev_char = comp_code[..prev_pos].chars().count();
        let q_tex = query_completions(comp_code, prev_char, false).expect("texture completions");
        assert!(q_tex.items.iter().any(|i| i.label == "prev"));
        assert!(q_tex.items.iter().any(|i| i.label == "prev_sampler"));
    }

    #[test]
    fn live_wgsl_validation_supports_pixel_render_and_compute_shaders_with_bindings() {
        // 1. All bundled shader examples must produce zero false positives
        for (name, src) in [
            (
                "pixel_shader.rs",
                include_str!("../../../examples/pixel_shader.rs"),
            ),
            (
                "render_shader.rs",
                include_str!("../../../examples/render_shader.rs"),
            ),
            (
                "compute_particles.rs",
                include_str!("../../../examples/compute_particles.rs"),
            ),
            (
                "spinning_cube.rs",
                include_str!("../../../examples/spinning_cube.rs"),
            ),
            (
                "feedback_trails.rs",
                include_str!("../../../examples/feedback_trails.rs"),
            ),
        ] {
            let diags = validate_wgsl_blocks(src);
            assert!(
                diags.is_empty(),
                "{name} must produce zero WGSL diagnostics, got: {diags:#?}"
            );
        }

        // 2. Valid RenderShader with Varyings, .highlight, .buffer, .uniform(Matrix4 & Texture)
        let valid_render = r##"
use hipparchia::prelude::*;
#[derive(Default)]
struct S {
    pts: Buffer,
    tex: Texture,
    proj: Matrix4,
    rs: RenderShader,
}
impl Sketch for S {
    fn setup(&mut self) {
        self.pts = Buffer::new::<Float4>(32);
        self.tex = Texture::new(32, 32);
        self.rs = RenderShader::new(r#"
            struct Varyings { uv: vec2f }
            fn vertex(index: u32, instance: u32) -> Vertex {
                let p = pts[index];
                let clip = u.proj * vec4f(p.xyz, 1.0);
                return Vertex(clip, Varyings(p.xy));
            }
            fn fragment(v: Varyings) -> vec4f {
                return tex_sample(albedo, albedo_sampler, v.uv);
            }
        "#)
        .highlight(HighlightColor::Cyan)
        .buffer("pts", &self.pts)
        .uniform("proj", self.proj)
        .uniform("albedo", &self.tex);
    }
}
"##;
        assert!(
            validate_wgsl_blocks(valid_render).is_empty(),
            "valid RenderShader must produce zero diagnostics, got: {:?}",
            validate_wgsl_blocks(valid_render)
        );

        // 3. Invalid RenderShader maps error to exact Rust line and column
        let invalid_render = concat!(
            "use hipparchia::prelude::*;\n",         // line 1
            "fn setup() {\n",                        // line 2
            "    let _r = RenderShader::new(r#\"\n", // line 3
            "        fn vertex(index: u32, instance: u32) -> Vertex {\n", // line 4
            "            return Vertex(bad_pos);\n", // line 5
            "        }\n",                           // line 6
            "        fn fragment() -> vec4f { return vec4f(1.0); }\n", // line 7
            "    \"#);\n",                           // line 8
            "}\n",                                   // line 9
        );
        let r_diags = validate_wgsl_blocks(invalid_render);
        assert_eq!(
            r_diags.len(),
            1,
            "expected 1 RenderShader diagnostic, got: {r_diags:#?}"
        );
        assert_eq!(r_diags[0].code.as_deref(), Some("WGSL"));
        assert_eq!(r_diags[0].line_start, 5);
        assert_eq!(
            r_diags[0].column_start,
            invalid_render
                .lines()
                .nth(4)
                .unwrap()
                .find("bad_pos")
                .unwrap()
                + 1
        );

        // 4. Valid ComputeShader with .buffer, .buffer_read, .texture, .texture_read, hash helpers
        let valid_compute = r##"
use hipparchia::prelude::*;
#[derive(Default)]
struct C {
    src_buf: Buffer,
    dst_buf: Buffer,
    out_tex: Texture,
    in_tex: Texture,
    cs: ComputeShader,
}
impl Sketch for C {
    fn setup(&mut self) {
        self.src_buf = Buffer::from_slice(&[Float2::new(1.0, 2.0)]);
        self.dst_buf = Buffer::new::<Float4>(16);
        self.out_tex = Texture::new(32, 32);
        self.in_tex = canvas_to_texture();
        self.cs = ComputeShader::new(r#"
            fn main(id: vec3u) {
                let seed = hash21(vec2f(id.xy));
                let s = src_buf[0u];
                dst_buf[id.x] = vec4f(s, seed, u.gain);
                let prev = tex_load(in_tex, id.xy);
                write_out_tex(id.xy, clamp(tex_gray(prev) + seed * 0.1, 0.0, 1.0), false);
            }
        "#)
        .uniform("gain", 0.5)
        .buffer_read("src_buf", &self.src_buf)
        .buffer("dst_buf", &self.dst_buf)
        .texture("out_tex", &self.out_tex)
        .texture_read("in_tex", &self.in_tex);
    }
}
"##;
        assert!(
            validate_wgsl_blocks(valid_compute).is_empty(),
            "valid ComputeShader must produce zero diagnostics, got: {:?}",
            validate_wgsl_blocks(valid_compute)
        );

        // 5. Invalid ComputeShader (unbound identifier & writing to read-only buffer)
        let invalid_compute = concat!(
            "use hipparchia::prelude::*;\n",                 // line 1
            "fn setup() {\n",                                // line 2
            "    let b = Buffer::new::<Float4>(8);\n",       // line 3
            "    let _c = ComputeShader::new(r#\"\n",        // line 4
            "        fn main(id: vec3u) {\n",                // line 5
            "            missing_buf[id.x] = vec4f(1.0);\n", // line 6
            "        }\n",                                   // line 7
            "    \"#).buffer(\"pts\", &b);\n",               // line 8
            "}\n",                                           // line 9
        );
        let c_diags = validate_wgsl_blocks(invalid_compute);
        assert_eq!(
            c_diags.len(),
            1,
            "expected 1 ComputeShader diagnostic, got: {c_diags:#?}"
        );
        assert_eq!(c_diags[0].code.as_deref(), Some("WGSL"));
        assert_eq!(c_diags[0].line_start, 6);
        assert_eq!(
            c_diags[0].column_start,
            invalid_compute
                .lines()
                .nth(5)
                .unwrap()
                .find("missing_buf")
                .unwrap()
                + 1
        );
    }

    #[test]
    fn shader_stage_autocomplete_offers_stage_snippets_buffers_textures_and_builders() {
        let code = r##"
use hipparchia::prelude::*;
#[derive(Default)]
struct StageDemo {
    pts: Buffer,
    trail: Texture,
    rs: RenderShader,
    cs: ComputeShader,
}
impl Sketch for StageDemo {
    fn setup(&mut self) {
        self.pts = Buffer::new::<Float4>(64);
        self.trail = Texture::new(64, 64);
        self.rs = RenderShader::new(r#"
            ver
            pts
            canv
        "#)
        .buffer("pts", &self.pts);
        self.cs = ComputeShader::new(r#"
            mai
            write_
            hash1
            canv
        "#)
        .buffer("pts", &self.pts)
        .texture("trail", &self.trail);
        let _ch = RenderShader::new("").
        let _cc = ComputeShader::new("").
    }
}
"##;
        let query_after = |needle: &str| {
            let pos = code.find(needle).unwrap() + needle.len();
            query_completions(code, code[..pos].chars().count(), false)
        };

        // RenderShader WGSL: vertex snippet + bound buffer, no `canvas`
        let q_ver = query_after("            ver").expect("vertex snippet");
        assert!(q_ver
            .items
            .iter()
            .any(|i| i.label == "vertex" && i.kind == CompletionKind::Snippet));
        let q_pts = query_after("            pts").expect("bound buffer");
        assert!(q_pts
            .items
            .iter()
            .any(|i| i.label == "pts" && i.signature.contains("array<vec4f>")));
        let q_rcanv = query_after("            canv");
        assert!(
            q_rcanv.is_none() || !q_rcanv.unwrap().items.iter().any(|i| i.label == "canvas"),
            "canvas(uv) must not be offered inside RenderShader"
        );

        // ComputeShader WGSL: main snippet + write_trail + hash helpers, no `canvas`
        let q_main = query_after("            mai").expect("main snippet");
        assert!(q_main
            .items
            .iter()
            .any(|i| i.label == "main" && i.kind == CompletionKind::Snippet));
        let q_wr = query_after("            write_").expect("write_trail helper");
        assert!(q_wr.items.iter().any(|i| i.label == "write_trail"));
        let q_hash = query_after("            hash1").expect("hash helpers in compute");
        assert!(q_hash.items.iter().any(|i| i.label == "hash12"));

        // Rust builder chaining distinguishes RenderShader vs ComputeShader
        let q_rs_chain = query_after("RenderShader::new(\"\").").expect("RenderShader chain");
        assert!(q_rs_chain.items.iter().any(|i| i.label == "highlight"));
        assert!(q_rs_chain.items.iter().any(|i| i.label == "buffer"));
        assert!(!q_rs_chain.items.iter().any(|i| i.label == "texture_read"));

        let q_cs_chain = query_after("ComputeShader::new(\"\").").expect("ComputeShader chain");
        assert!(q_cs_chain.items.iter().any(|i| i.label == "buffer_read"));
        assert!(q_cs_chain.items.iter().any(|i| i.label == "texture"));
        assert!(!q_cs_chain.items.iter().any(|i| i.label == "highlight"));
    }
}
