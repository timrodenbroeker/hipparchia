//! Zero-dependency Rust syntax highlighter plugin.
//!
//! Replaces heavy external grammar packs with a compact, single-pass Rust
//! tokenizer styled with the nine-color `SyntaxPalette` (same hues in the
//! dark and light themes, except types: cyan on dark, red on light, and
//! numbers: yellow on dark, blue on light; italics for strings, macros,
//! and comments), or the monochrome `MonoPalette` grayscale styling when
//! color highlighting is toggled off.
//! Pure `egui` — web-buildable.

use crate::diagnostics::{CompilerDiagnostic, DiagnosticSeverity};
use crate::plugin::{CommandSpec, EditorPlugin, KeybindingSpec, PluginRegistry};
use crate::theme::{MonoPalette, SyntaxPalette};
use eframe::egui::{
    text::{LayoutJob, TextFormat, TextWrapping},
    Color32, FontId, Stroke,
};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// Built-in plugin providing color and grayscale Rust syntax highlighting.
pub struct SyntaxPlugin;

impl EditorPlugin for SyntaxPlugin {
    fn id(&self) -> &'static str {
        "syntax"
    }

    fn name(&self) -> &'static str {
        "Rust Syntax Highlighting"
    }

    fn register(&self, reg: &mut PluginRegistry) {
        reg.add_command(CommandSpec {
            name: "toggle-syntax",
            aliases: &[],
            usage: "Toggle color / grayscale Rust syntax highlighting",
            description: "Switch between colored and grayscale Rust token highlighting",
            plugin_id: self.id(),
        });
        reg.add_keybinding(KeybindingSpec {
            keys: "Ctrl/Cmd+Shift+H",
            context: "Global",
            description: "Toggle syntax highlighting (Color / Grayscale)",
            plugin_id: self.id(),
        });
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenKind {
    Plain,
    Keyword,
    Type,
    StringLit,
    Number,
    Comment,
    MacroOrAttr,
    Punct,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CacheKey {
    code_hash: u64,
    code_len: usize,
    diagnostics_hash: u64,
    dark_mode: bool,
    syntax_enabled: bool,
    highlighted_line: Option<usize>,
    font_size_bits: u32,
}

/// Cached Rust syntax highlighter producing a non-wrapping `egui::text::LayoutJob`.
#[derive(Default)]
pub struct RustSyntaxHighlighter {
    last_key: Option<CacheKey>,
    last_job: Option<LayoutJob>,
}

impl RustSyntaxHighlighter {
    #[allow(clippy::too_many_arguments)]
    pub fn layout_job(
        &mut self,
        code: &str,
        diagnostics: &[CompilerDiagnostic],
        palette: MonoPalette,
        syntax_enabled: bool,
        highlighted_line: Option<usize>,
        font_size: f32,
    ) -> LayoutJob {
        let key = CacheKey {
            code_hash: hash_value(&code),
            code_len: code.len(),
            diagnostics_hash: hash_value(&diagnostics),
            dark_mode: palette.dark_mode,
            syntax_enabled,
            highlighted_line,
            font_size_bits: font_size.to_bits(),
        };

        if self.last_key.as_ref() == Some(&key) {
            if let Some(job) = &self.last_job {
                return job.clone();
            }
        }

        let job = build_rust_layout_job(
            code,
            diagnostics,
            palette,
            syntax_enabled,
            highlighted_line,
            font_size,
        );
        self.last_key = Some(key);
        self.last_job = Some(job.clone());
        job
    }
}

/// Builds a non-wrapping syntax-highlighted `LayoutJob` preserving the exact
/// source text (nine-color palette when `syntax_enabled` is true, grayscale
/// monochrome palette when false).
pub fn build_rust_layout_job(
    code: &str,
    diagnostics: &[CompilerDiagnostic],
    palette: MonoPalette,
    syntax_enabled: bool,
    highlighted_line: Option<usize>,
    font_size: f32,
) -> LayoutJob {
    let mut job = LayoutJob {
        wrap: TextWrapping::no_max_width(),
        ..Default::default()
    };
    let font_id = FontId::monospace(font_size);

    let mut lex_state = LineLexState::default();
    let mut offset = 0usize;
    let mut line_no = 1usize;

    while offset < code.len() {
        let rest = &code[offset..];
        let line_len = match rest.find('\n') {
            Some(pos) => pos + 1,
            None => rest.len(),
        };
        let line = &rest[..line_len];
        offset += line_len;

        let line_bg = line_background_color(line_no, diagnostics, highlighted_line, palette);
        let underlines = collect_line_underlines(line_no, diagnostics);

        let tokens = tokenize_rust_line(line, &mut lex_state);
        let mut col = 1usize;
        for (kind, slice) in tokens {
            let (fg, italics) = if syntax_enabled {
                style_for_token(kind, palette)
            } else {
                mono_style_for_token(kind, palette)
            };
            if underlines.is_empty() {
                job.append(
                    slice,
                    0.0,
                    TextFormat {
                        font_id: font_id.clone(),
                        color: fg,
                        background: line_bg,
                        italics,
                        ..Default::default()
                    },
                );
                col += slice.chars().count();
            } else {
                append_token_with_underlines(
                    &mut job,
                    slice,
                    &mut col,
                    &font_id,
                    fg,
                    line_bg,
                    italics,
                    palette,
                    &underlines,
                );
            }
        }

        line_no += 1;
    }

    job
}

/// Builds a syntax-highlighted `LayoutJob` for a fenced Coach code block
/// (supports Rust, WGSL, or plain monochrome fallback for other languages).
pub fn build_code_block_layout_job(
    code: &str,
    lang: &str,
    palette: MonoPalette,
    syntax_enabled: bool,
    font_size: f32,
) -> LayoutJob {
    let mut job = LayoutJob::default();
    let font_id = FontId::monospace(font_size);
    let clean_lang = lang.trim().to_ascii_lowercase();
    let is_rust = clean_lang.is_empty() || clean_lang == "rust" || clean_lang == "rs";
    let is_wgsl = clean_lang == "wgsl";

    if !is_rust && !is_wgsl {
        job.append(
            code,
            0.0,
            TextFormat {
                font_id,
                color: palette.fg,
                ..Default::default()
            },
        );
        return job;
    }

    let mut lex_state = LineLexState::default();
    let mut wgsl_comment_depth = 0usize;
    let mut offset = 0usize;

    while offset < code.len() {
        let rest = &code[offset..];
        let line_len = match rest.find('\n') {
            Some(pos) => pos + 1,
            None => rest.len(),
        };
        let line = &rest[..line_len];
        offset += line_len;

        let mut tokens = Vec::new();
        if is_wgsl {
            tokenize_wgsl_segment(line, &mut wgsl_comment_depth, &mut tokens);
        } else {
            tokens = tokenize_rust_line(line, &mut lex_state);
        }

        for (kind, slice) in tokens {
            let (fg, italics) = if syntax_enabled {
                style_for_token(kind, palette)
            } else {
                mono_style_for_token(kind, palette)
            };
            job.append(
                slice,
                0.0,
                TextFormat {
                    font_id: font_id.clone(),
                    color: fg,
                    italics,
                    ..Default::default()
                },
            );
        }
    }

    job
}

fn style_for_token(kind: TokenKind, p: MonoPalette) -> (Color32, bool) {
    let s = SyntaxPalette::for_mode(p.dark_mode);
    match kind {
        // Keywords, types & numbers: solid palette colors
        TokenKind::Keyword => (s.keyword, false),
        TokenKind::Type => (s.ty, false),
        TokenKind::Number => (s.number, false),
        // Strings & macros/attributes: palette color italic
        TokenKind::StringLit => (s.string, true),
        TokenKind::MacroOrAttr => (s.macro_or_attr, true),
        // Identifiers & punctuation
        TokenKind::Plain => (s.plain, false),
        TokenKind::Punct => (s.punct, false),
        // Comments: gray italic
        TokenKind::Comment => (s.comment, true),
    }
}

fn mono_style_for_token(kind: TokenKind, p: MonoPalette) -> (Color32, bool) {
    match kind {
        // Keywords, types & numbers: crisp primary foreground
        TokenKind::Keyword => (p.fg, false),
        TokenKind::Type => (p.fg, false),
        TokenKind::Number => (p.fg, false),
        // Strings & macros/attributes: primary foreground italic
        TokenKind::StringLit => (p.fg, true),
        TokenKind::MacroOrAttr => (p.fg, true),
        // Identifiers & punctuation: muted gray
        TokenKind::Plain => (p.muted, false),
        TokenKind::Punct => (p.muted, false),
        // Comments: muted gray italic
        TokenKind::Comment => (p.muted, true),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ShaderCallState {
    #[default]
    None,
    SawPixelShader,
    SawFirstColon,
    SawColonColon,
    SawNew,
    InNewArgs,
}

#[derive(Debug, Clone, Copy, Default)]
struct LineLexState {
    block_comment_depth: usize,
    raw_string_hashes: Option<usize>,
    in_wgsl_raw_string: bool,
    wgsl_block_comment_depth: usize,
    shader_call_state: ShaderCallState,
}

/// Checks whether `line[pos..]` starts a Rust raw string (`r"..."`, `r#"..."#`,
/// `br#"..."#`, `cr#"..."#`). Returns `Some((open_end, hashes, is_plain_raw))`.
fn match_raw_string_open(line: &str, pos: usize) -> Option<(usize, usize, bool)> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let (r_idx, is_plain_raw) = if pos < len && bytes[pos] == b'r' {
        (pos, true)
    } else if pos + 1 < len && (bytes[pos] == b'b' || bytes[pos] == b'c') && bytes[pos + 1] == b'r'
    {
        (pos + 1, false)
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
        Some((j + 1, hashes, is_plain_raw))
    } else {
        None
    }
}

/// Finds the first closing raw-string delimiter (`"` followed by `hashes` `#`)
/// in `line[from..]`. Returns `Some((quote_idx, close_end))`.
fn find_raw_string_close(line: &str, from: usize, hashes: usize) -> Option<(usize, usize)> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = from;
    while i < len {
        if bytes[i] == b'"' {
            let mut k = i + 1;
            let mut matched = 0usize;
            while matched < hashes && k < len && bytes[k] == b'#' {
                matched += 1;
                k += 1;
            }
            if matched == hashes {
                return Some((i, k));
            }
        }
        i += char_len_at(line, i);
    }
    None
}

fn tokenize_wgsl_segment<'a>(
    seg: &'a str,
    block_comment_depth: &mut usize,
    out: &mut Vec<(TokenKind, &'a str)>,
) {
    let bytes = seg.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        if *block_comment_depth > 0 {
            let start = i;
            while i < len {
                if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    *block_comment_depth += 1;
                    i += 2;
                } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    *block_comment_depth -= 1;
                    i += 2;
                    if *block_comment_depth == 0 {
                        break;
                    }
                } else {
                    i += char_len_at(seg, i);
                }
            }
            out.push((TokenKind::Comment, &seg[start..i]));
            continue;
        }

        if bytes[i].is_ascii_whitespace() {
            let start = i;
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push((TokenKind::Plain, &seg[start..i]));
            continue;
        }

        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            out.push((TokenKind::Comment, &seg[i..]));
            break;
        }

        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            let start = i;
            *block_comment_depth = 1;
            i += 2;
            while i < len && *block_comment_depth > 0 {
                if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    *block_comment_depth += 1;
                    i += 2;
                } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    *block_comment_depth -= 1;
                    i += 2;
                } else {
                    i += char_len_at(seg, i);
                }
            }
            out.push((TokenKind::Comment, &seg[start..i]));
            continue;
        }

        // WGSL attributes like @builtin, @location, @fragment
        if bytes[i] == b'@' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push((TokenKind::MacroOrAttr, &seg[start..i]));
            continue;
        }

        // Numbers
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < len
                && (bytes[i].is_ascii_alphanumeric()
                    || bytes[i] == b'_'
                    || (bytes[i] == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit()))
            {
                i += 1;
            }
            out.push((TokenKind::Number, &seg[start..i]));
            continue;
        }

        // Identifiers, WGSL keywords, WGSL types
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &seg[start..i];
            if is_wgsl_keyword(ident) {
                out.push((TokenKind::Keyword, ident));
            } else if is_wgsl_type(ident) {
                out.push((TokenKind::Type, ident));
            } else {
                out.push((TokenKind::Plain, ident));
            }
            continue;
        }

        let start = i;
        i += char_len_at(seg, i);
        out.push((TokenKind::Punct, &seg[start..i]));
    }
}

fn is_wgsl_keyword(ident: &str) -> bool {
    matches!(
        ident,
        "alias"
            | "break"
            | "case"
            | "const"
            | "continue"
            | "default"
            | "discard"
            | "else"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "let"
            | "loop"
            | "override"
            | "return"
            | "struct"
            | "switch"
            | "true"
            | "var"
            | "while"
    )
}

fn is_wgsl_type(ident: &str) -> bool {
    matches!(
        ident,
        "bool"
            | "f16"
            | "f32"
            | "i32"
            | "u32"
            | "vec2"
            | "vec3"
            | "vec4"
            | "vec2f"
            | "vec3f"
            | "vec4f"
            | "vec2i"
            | "vec3i"
            | "vec4i"
            | "vec2u"
            | "vec3u"
            | "vec4u"
            | "vec2h"
            | "vec3h"
            | "vec4h"
            | "mat2x2"
            | "mat3x3"
            | "mat4x4"
            | "mat2x2f"
            | "mat3x3f"
            | "mat4x4f"
            | "array"
            | "sampler"
            | "texture_2d"
            | "texture_storage_2d"
            | "Vertex"
            | "Varyings"
    )
}

fn tokenize_rust_line<'a>(line: &'a str, state: &mut LineLexState) -> Vec<(TokenKind, &'a str)> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut out = Vec::new();

    while i < len {
        // Inside multi-line raw string r#"..."#
        if let Some(hashes) = state.raw_string_hashes {
            match find_raw_string_close(line, i, hashes) {
                Some((quote_idx, close_end)) => {
                    if state.in_wgsl_raw_string {
                        if quote_idx > i {
                            tokenize_wgsl_segment(
                                &line[i..quote_idx],
                                &mut state.wgsl_block_comment_depth,
                                &mut out,
                            );
                        }
                        out.push((TokenKind::StringLit, &line[quote_idx..close_end]));
                    } else {
                        out.push((TokenKind::StringLit, &line[i..close_end]));
                    }
                    state.raw_string_hashes = None;
                    state.in_wgsl_raw_string = false;
                    state.wgsl_block_comment_depth = 0;
                    state.shader_call_state = ShaderCallState::None;
                    i = close_end;
                }
                None => {
                    if state.in_wgsl_raw_string {
                        tokenize_wgsl_segment(
                            &line[i..],
                            &mut state.wgsl_block_comment_depth,
                            &mut out,
                        );
                    } else {
                        out.push((TokenKind::StringLit, &line[i..]));
                    }
                    break;
                }
            }
            continue;
        }

        // Inside multi-line /* ... */ comment
        if state.block_comment_depth > 0 {
            let start = i;
            while i < len {
                if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    state.block_comment_depth += 1;
                    i += 2;
                } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    state.block_comment_depth -= 1;
                    i += 2;
                    if state.block_comment_depth == 0 {
                        break;
                    }
                } else {
                    i += char_len_at(line, i);
                }
            }
            out.push((TokenKind::Comment, &line[start..i]));
            continue;
        }

        // Whitespace
        if bytes[i].is_ascii_whitespace() {
            let start = i;
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push((TokenKind::Plain, &line[start..i]));
            continue;
        }

        // Line comment //
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            out.push((TokenKind::Comment, &line[i..]));
            break;
        }

        // Block comment /*
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            let start = i;
            state.block_comment_depth = 1;
            i += 2;
            while i < len && state.block_comment_depth > 0 {
                if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    state.block_comment_depth += 1;
                    i += 2;
                } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    state.block_comment_depth -= 1;
                    i += 2;
                } else {
                    i += char_len_at(line, i);
                }
            }
            out.push((TokenKind::Comment, &line[start..i]));
            continue;
        }

        // Attributes #[...] or #![...]
        if bytes[i] == b'#'
            && ((i + 1 < len && bytes[i + 1] == b'[')
                || (i + 2 < len && bytes[i + 1] == b'!' && bytes[i + 2] == b'['))
        {
            let start = i;
            let mut bracket_depth = 0usize;
            while i < len {
                match bytes[i] {
                    b'[' => bracket_depth += 1,
                    b']' => {
                        bracket_depth = bracket_depth.saturating_sub(1);
                        if bracket_depth == 0 {
                            i += 1;
                            break;
                        }
                    }
                    _ => {}
                }
                i += char_len_at(line, i);
            }
            state.shader_call_state = ShaderCallState::None;
            out.push((TokenKind::MacroOrAttr, &line[start..i]));
            continue;
        }

        // Raw string literal r"...", r#"..."#, br#"..."#, cr#"..."#
        if let Some((open_end, hashes, is_plain_raw)) = match_raw_string_open(line, i) {
            let is_wgsl = is_plain_raw && state.shader_call_state == ShaderCallState::InNewArgs;
            state.shader_call_state = ShaderCallState::None;
            if is_wgsl {
                out.push((TokenKind::StringLit, &line[i..open_end]));
                state.raw_string_hashes = Some(hashes);
                state.in_wgsl_raw_string = true;
                state.wgsl_block_comment_depth = 0;
                i = open_end;
            } else if let Some((_, close_end)) = find_raw_string_close(line, open_end, hashes) {
                out.push((TokenKind::StringLit, &line[i..close_end]));
                i = close_end;
            } else {
                out.push((TokenKind::StringLit, &line[i..]));
                state.raw_string_hashes = Some(hashes);
                state.in_wgsl_raw_string = false;
                break;
            }
            continue;
        }

        // String literal "..."
        if bytes[i] == b'"' {
            let start = i;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 1;
                    i += char_len_at(line, i);
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += char_len_at(line, i);
                }
            }
            state.shader_call_state = ShaderCallState::None;
            out.push((TokenKind::StringLit, &line[start..i]));
            continue;
        }

        // Char literal 'a' / '\n' vs lifetime 'a
        if bytes[i] == b'\'' {
            let start = i;
            state.shader_call_state = ShaderCallState::None;
            if let Some(end) = match_char_literal(line, i) {
                i = end;
                out.push((TokenKind::StringLit, &line[start..i]));
                continue;
            }
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push((TokenKind::MacroOrAttr, &line[start..i]));
            continue;
        }

        // Numbers
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < len
                && (bytes[i].is_ascii_alphanumeric()
                    || bytes[i] == b'_'
                    || (bytes[i] == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit()))
            {
                i += 1;
            }
            state.shader_call_state = ShaderCallState::None;
            out.push((TokenKind::Number, &line[start..i]));
            continue;
        }

        // Identifiers, keywords, types, macros
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &line[start..i];
            if i < len && bytes[i] == b'!' {
                i += 1;
                state.shader_call_state = ShaderCallState::None;
                out.push((TokenKind::MacroOrAttr, &line[start..i]));
            } else {
                state.shader_call_state = match (state.shader_call_state, ident) {
                    (_, "PixelShader" | "RenderShader" | "ComputeShader") => {
                        ShaderCallState::SawPixelShader
                    }
                    (ShaderCallState::SawColonColon, "new") => ShaderCallState::SawNew,
                    _ => ShaderCallState::None,
                };
                if is_rust_keyword(ident) {
                    out.push((TokenKind::Keyword, ident));
                } else if is_rust_type(ident) {
                    out.push((TokenKind::Type, ident));
                } else {
                    out.push((TokenKind::Plain, ident));
                }
            }
            continue;
        }

        // Punctuation / operators
        let start = i;
        let b = bytes[i];
        state.shader_call_state = match (state.shader_call_state, b) {
            (ShaderCallState::SawPixelShader, b':') => ShaderCallState::SawFirstColon,
            (ShaderCallState::SawFirstColon, b':') => ShaderCallState::SawColonColon,
            (ShaderCallState::SawNew, b'(') => ShaderCallState::InNewArgs,
            _ => ShaderCallState::None,
        };
        i += char_len_at(line, i);
        out.push((TokenKind::Punct, &line[start..i]));
    }

    out
}

fn match_char_literal(line: &str, start: usize) -> Option<usize> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = start + 1;
    if i >= len {
        return None;
    }
    if bytes[i] == b'\\' {
        i += 1;
        if i >= len {
            return None;
        }
        i += char_len_at(line, i);
        while i < len && bytes[i] != b'\'' && i - start <= 10 {
            if bytes[i] == b'\n' {
                return None;
            }
            i += char_len_at(line, i);
        }
        if i < len && bytes[i] == b'\'' {
            return Some(i + 1);
        }
        None
    } else {
        let ch_len = char_len_at(line, i);
        let after = i + ch_len;
        if after < len && bytes[after] == b'\'' {
            Some(after + 1)
        } else {
            None
        }
    }
}

fn char_len_at(s: &str, byte_idx: usize) -> usize {
    s[byte_idx..].chars().next().map_or(1, char::len_utf8)
}

fn is_rust_keyword(ident: &str) -> bool {
    matches!(
        ident,
        "as" | "async"
            | "await"
            | "break"
            | "const"
            | "continue"
            | "crate"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "Self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
    )
}

fn is_rust_type(ident: &str) -> bool {
    if matches!(
        ident,
        "bool"
            | "char"
            | "str"
            | "f32"
            | "f64"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
    ) {
        return true;
    }
    // PascalCase types / enums (Sketch, Context, GifMode, Option, Vec, etc.)
    ident.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        && ident.chars().any(|c| c.is_ascii_lowercase())
}

#[allow(clippy::too_many_arguments)]
fn append_token_with_underlines(
    job: &mut LayoutJob,
    text: &str,
    col_cursor: &mut usize,
    font_id: &FontId,
    fg: Color32,
    line_bg: Color32,
    italics: bool,
    palette: MonoPalette,
    underlines: &[(usize, usize, DiagnosticSeverity)],
) {
    let mut chunk_start_byte = 0usize;
    let mut current_sev: Option<DiagnosticSeverity> = None;
    let mut has_started = false;

    for (byte_idx, ch) in text.char_indices() {
        let col = *col_cursor;
        *col_cursor += 1;

        let sev = if ch == '\n' || ch == '\r' {
            None
        } else {
            strongest_underline_at(col, underlines)
        };

        if !has_started {
            has_started = true;
            current_sev = sev;
            chunk_start_byte = byte_idx;
        } else if sev != current_sev {
            let slice = &text[chunk_start_byte..byte_idx];
            append_styled_slice(
                job,
                slice,
                font_id,
                fg,
                line_bg,
                italics,
                palette,
                current_sev,
            );
            chunk_start_byte = byte_idx;
            current_sev = sev;
        }
    }

    if has_started && chunk_start_byte < text.len() {
        let slice = &text[chunk_start_byte..];
        append_styled_slice(
            job,
            slice,
            font_id,
            fg,
            line_bg,
            italics,
            palette,
            current_sev,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn append_styled_slice(
    job: &mut LayoutJob,
    slice: &str,
    font_id: &FontId,
    fg: Color32,
    line_bg: Color32,
    italics: bool,
    palette: MonoPalette,
    underline_sev: Option<DiagnosticSeverity>,
) {
    let underline = match underline_sev {
        Some(DiagnosticSeverity::Error) => Stroke::new(2.0, palette.fg),
        Some(DiagnosticSeverity::Warning) => Stroke::new(1.0, palette.muted),
        _ => Stroke::NONE,
    };
    job.append(
        slice,
        0.0,
        TextFormat {
            font_id: font_id.clone(),
            color: fg,
            background: line_bg,
            italics,
            underline,
            ..Default::default()
        },
    );
}

fn strongest_underline_at(
    col: usize,
    underlines: &[(usize, usize, DiagnosticSeverity)],
) -> Option<DiagnosticSeverity> {
    let mut best: Option<DiagnosticSeverity> = None;
    for &(start, end, sev) in underlines {
        let end_eff = end.max(start + 1);
        if col >= start && col < end_eff {
            best = Some(match best {
                Some(prev) => prev.min(sev),
                None => sev,
            });
        }
    }
    best
}

fn collect_line_underlines(
    line_no: usize,
    diagnostics: &[CompilerDiagnostic],
) -> Vec<(usize, usize, DiagnosticSeverity)> {
    let mut out = Vec::new();
    for d in diagnostics {
        if line_no < d.line_start || line_no > d.line_end {
            continue;
        }
        let col_start = if line_no == d.line_start {
            d.column_start.max(1)
        } else {
            1
        };
        let col_end = if line_no == d.line_end {
            d.column_end.max(col_start + 1)
        } else {
            usize::MAX
        };
        out.push((col_start, col_end, d.severity));
    }
    out
}

fn line_background_color(
    line_no: usize,
    diagnostics: &[CompilerDiagnostic],
    highlighted_line: Option<usize>,
    palette: MonoPalette,
) -> Color32 {
    if highlighted_line == Some(line_no) {
        return palette.surface;
    }

    let has_diag = diagnostics.iter().any(|d| {
        line_no >= d.line_start
            && line_no <= d.line_end
            && matches!(
                d.severity,
                DiagnosticSeverity::Error | DiagnosticSeverity::Warning
            )
    });
    if has_diag {
        palette.surface
    } else {
        Color32::TRANSPARENT
    }
}

fn hash_value<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// Converts a 1-based `(line, col)` location into a 0-based Unicode character
/// offset suitable for `egui::text::CCursor::new`.
pub fn line_col_to_char_index(code: &str, target_line: usize, target_col: usize) -> usize {
    let target_line = target_line.max(1);
    let target_col = target_col.max(1);

    let mut current_line = 1usize;
    let mut current_col = 1usize;
    let mut char_idx = 0usize;

    for ch in code.chars() {
        if current_line == target_line && current_col >= target_col {
            return char_idx;
        }
        if ch == '\n' {
            if current_line == target_line {
                return char_idx;
            }
            current_line += 1;
            current_col = 1;
        } else {
            current_col += 1;
        }
        char_idx += 1;
    }

    char_idx
}

/// Converts a 0-based Unicode character offset back to 1-based `(line, col)`.
pub fn char_index_to_line_col(code: &str, target_char_idx: usize) -> (usize, usize) {
    let mut line = 1usize;
    let mut col = 1usize;
    for (idx, ch) in code.chars().enumerate() {
        if idx >= target_char_idx {
            break;
        }
        if ch == '\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_job_preserves_exact_source_text_and_uses_syntax_palette_colors() {
        let code = "// comment\nuse hipparchia::prelude::*;\nfn main() {\n    let x: u32 = \"oops\";\n    let n = 7;\n}\n";
        let diag = CompilerDiagnostic {
            severity: DiagnosticSeverity::Error,
            code: Some("E0308".to_string()),
            message: "mismatched types".to_string(),
            label: Some("expected `u32`, found `&str`".to_string()),
            notes: Vec::new(),
            line_start: 4,
            line_end: 4,
            column_start: 18,
            column_end: 24,
            rendered: String::new(),
        };

        let palette = MonoPalette::for_mode(true);
        let job = build_rust_layout_job(code, &[diag], palette, true, None, 13.0);
        assert_eq!(job.text, code);
        assert!(
            job.sections.len() > 6,
            "expected multiple tokenized syntax sections"
        );
        assert!(
            job.sections
                .iter()
                .any(|s| s.format.underline != Stroke::NONE),
            "expected diagnostic underline on error span"
        );
        // Every token color in the syntax job must come from the nine-color palette
        let s = SyntaxPalette::for_mode(true);
        let allowed = [
            s.plain,
            s.keyword,
            s.ty,
            s.string,
            s.number,
            s.comment,
            s.macro_or_attr,
            s.punct,
        ];
        for sec in &job.sections {
            assert!(
                allowed.contains(&sec.format.color),
                "unexpected token color {:?}",
                sec.format.color
            );
        }
        // The sample contains a keyword, a string, a number, and a comment,
        // so their palette colors must actually appear.
        for expected in [s.keyword, s.string, s.number, s.comment] {
            assert!(
                job.sections.iter().any(|sec| sec.format.color == expected),
                "expected palette color {:?} in sections",
                expected
            );
        }
    }

    #[test]
    fn layout_job_uses_monochrome_grayscale_styling_when_syntax_disabled() {
        let code = "// comment\n#[allow(unused)]\nfn main() {\n    let x: u32 = \"oops\";\n    println!(\"{}\", 7);\n}\n";
        let diag = CompilerDiagnostic {
            severity: DiagnosticSeverity::Error,
            code: Some("E0308".to_string()),
            message: "mismatched types".to_string(),
            label: Some("expected `u32`, found `&str`".to_string()),
            notes: Vec::new(),
            line_start: 4,
            line_end: 4,
            column_start: 18,
            column_end: 24,
            rendered: String::new(),
        };

        for dark_mode in [true, false] {
            let palette = MonoPalette::for_mode(dark_mode);
            let job = build_rust_layout_job(
                code,
                std::slice::from_ref(&diag),
                palette,
                false,
                Some(2),
                13.0,
            );
            assert_eq!(job.text, code);
            assert!(
                job.sections.len() > 6,
                "expected multiple tokenized grayscale sections"
            );
            assert!(
                job.sections
                    .iter()
                    .any(|s| s.format.underline != Stroke::NONE),
                "expected diagnostic underline on error span"
            );

            // Every token color must be monochrome from MonoPalette (fg or muted)
            for sec in &job.sections {
                let c = sec.format.color;
                assert_eq!(c.r(), c.g());
                assert_eq!(c.g(), c.b());
                assert!(
                    c == palette.fg || c == palette.muted,
                    "unexpected grayscale color {:?}",
                    c
                );
            }

            let find_token = |needle: &str| {
                let pos = job
                    .text
                    .find(needle)
                    .unwrap_or_else(|| panic!("sample code missing {needle:?}"));
                let needle_end = pos + needle.len();
                job.sections
                    .iter()
                    .find(|sec| {
                        let start = usize::from(sec.byte_range.start);
                        let end = usize::from(sec.byte_range.end);
                        start <= pos && needle_end <= end
                    })
                    .unwrap_or_else(|| panic!("missing token section covering {needle:?}"))
            };

            // Comment: muted gray italic
            let comment = find_token("// comment");
            assert_eq!(comment.format.color, palette.muted);
            assert!(comment.format.italics);

            // Attribute & macro: primary foreground italic; highlighted line keeps surface bg
            let attr = find_token("#[allow(unused)]");
            assert_eq!(attr.format.color, palette.fg);
            assert!(attr.format.italics);
            assert_eq!(attr.format.background, palette.surface);

            let mac = find_token("println!");
            assert_eq!(mac.format.color, palette.fg);
            assert!(mac.format.italics);

            // Keywords, types & numbers: primary foreground, non-italic
            for tok in ["fn", "let", "u32", "7"] {
                let sec = find_token(tok);
                assert_eq!(sec.format.color, palette.fg);
                assert!(!sec.format.italics);
            }

            // Strings: primary foreground italic (and keeps error diagnostic underline)
            let string_tok = find_token("\"oops\"");
            assert_eq!(string_tok.format.color, palette.fg);
            assert!(string_tok.format.italics);
            assert_ne!(string_tok.format.underline, Stroke::NONE);

            // Identifiers & punctuation: muted gray, non-italic
            for tok in ["main", ";"] {
                let sec = find_token(tok);
                assert_eq!(sec.format.color, palette.muted);
                assert!(!sec.format.italics);
            }
        }
    }

    #[test]
    fn line_col_round_trips_with_char_index() {
        let code = "line1\nline2\nline3";
        assert_eq!(line_col_to_char_index(code, 1, 1), 0);
        assert_eq!(line_col_to_char_index(code, 2, 1), 6);
        assert_eq!(line_col_to_char_index(code, 2, 4), 9);
        assert_eq!(char_index_to_line_col(code, 0), (1, 1));
        assert_eq!(char_index_to_line_col(code, 6), (2, 1));
        assert_eq!(char_index_to_line_col(code, 9), (2, 4));
    }

    #[test]
    fn multiline_raw_string_stays_string_and_resumes_rust_after_close() {
        let code = "let s = r#\"\nfn not_keyword \"quoted\"\n\"#;\nlet x: u32 = 42;\n";
        let palette = MonoPalette::for_mode(true);
        let s = SyntaxPalette::for_mode(true);
        let job = build_rust_layout_job(code, &[], palette, true, None, 13.0);
        assert_eq!(job.text, code);

        let color_of = |needle: &str| {
            let pos = job.text.find(needle).unwrap();
            let end = pos + needle.len();
            job.sections
                .iter()
                .find(|sec| {
                    usize::from(sec.byte_range.start) <= pos
                        && end <= usize::from(sec.byte_range.end)
                })
                .unwrap()
                .format
                .color
        };

        assert_eq!(color_of("fn not_keyword"), s.string);
        assert_eq!(color_of("u32"), s.ty);
        assert_eq!(color_of("42"), s.number);
    }

    #[test]
    fn pixel_shader_raw_string_highlights_wgsl_tokens() {
        let code = concat!(
            "let sh = PixelShader::new(\n",
            "    r#\"\n",
            "    // wgsl comment\n",
            "    fn shade(uv: vec2f, color: vec4f) -> vec4f {\n",
            "        return vec4f(uv, 0.5, 1.0);\n",
            "    }\n",
            "    \"#,\n",
            ");\n",
        );
        let palette = MonoPalette::for_mode(true);
        let s = SyntaxPalette::for_mode(true);
        let job = build_rust_layout_job(code, &[], palette, true, None, 13.0);
        assert_eq!(job.text, code);

        let color_of = |needle: &str| {
            let pos = job.text.find(needle).unwrap();
            let end = pos + needle.len();
            job.sections
                .iter()
                .find(|sec| {
                    usize::from(sec.byte_range.start) <= pos
                        && end <= usize::from(sec.byte_range.end)
                })
                .unwrap()
                .format
                .color
        };

        assert_eq!(color_of("r#\""), s.string);
        assert_eq!(color_of("// wgsl comment"), s.comment);
        assert_eq!(color_of("return"), s.keyword);
        assert_eq!(color_of("vec2f"), s.ty);
        assert_eq!(color_of("0.5"), s.number);
        assert_eq!(color_of("\"#"), s.string);
    }

    #[test]
    fn render_and_compute_shader_raw_strings_highlight_wgsl_tokens() {
        let code = concat!(
            "let rs = RenderShader::new(r#\"\n",
            "    // render comment\n",
            "    struct Varyings { bright: f32 }\n",
            "    fn vertex(index: u32, instance: u32) -> Vertex {\n",
            "        return Vertex(vec2f(0.0, 0.0), Varyings(1.0));\n",
            "    }\n",
            "\"#);\n",
            "let cs = ComputeShader::new(r#\"\n",
            "    // compute comment\n",
            "    fn main(id: vec3u) {\n",
            "        let x = hash11(f32(id.x));\n",
            "    }\n",
            "\"#);\n",
        );
        let palette = MonoPalette::for_mode(true);
        let s = SyntaxPalette::for_mode(true);
        let job = build_rust_layout_job(code, &[], palette, true, None, 13.0);
        assert_eq!(job.text, code);

        let color_of = |needle: &str| {
            let pos = job.text.find(needle).unwrap();
            let end = pos + needle.len();
            job.sections
                .iter()
                .find(|sec| {
                    usize::from(sec.byte_range.start) <= pos
                        && end <= usize::from(sec.byte_range.end)
                })
                .unwrap()
                .format
                .color
        };

        assert_eq!(color_of("// render comment"), s.comment);
        assert_eq!(color_of("Varyings"), s.ty);
        assert_eq!(color_of("Vertex"), s.ty);
        assert_eq!(color_of("return"), s.keyword);
        assert_eq!(color_of("// compute comment"), s.comment);
        assert_eq!(color_of("vec3u"), s.ty);
    }
}
