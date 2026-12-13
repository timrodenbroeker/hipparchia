//! AI Coach core: BM25 reference retrieval, grounded prompt assembly,
//! OpenAI-compatible local/remote streaming client (`ureq`), model discovery
//! (`GET /v1/models`), and CODE compile-gate verification.

use crate::coach_agent::{run_agent_edit_turn, AgentToolbox, McpLimits, StagedEdit};
use crate::coach_catalogue::{CoachRefDoc, COACH_API_CARD, COACH_REFERENCE_DOCS};
use crate::coach_cli::{
    backend_for_tool, discover_cli_binary, probe_cli_tool, run_cli_coach_turn_guarded,
    CliAgentError, CliProbeOutcome, CliTimeouts, CliTurnRequest, SharedOpenCodeSession,
    AGENT_CLI_TIMEOUTS,
};
use crate::coach_format::{is_thinking_capable_model, split_thinking_output};
use crate::coach_models::{download_model_with_progress, CoachBuiltinModel, ModelDownloadError};
use crate::coach_sidecar::{
    start_sidecar, SidecarExitReport, SidecarStartConfig, SidecarStartOutcome,
};
use crate::compiler::{compile_sketch, CompilerConfig};
use crate::diagnostics::{CompilerDiagnostic, DiagnosticSeverity};
use crate::settings::{CliAgentTool, CoachEngine};
use crate::toolchain::Toolchain;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::io::{BufRead, BufReader};
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

/// Default local OpenAI-compatible endpoint (Ollama).
pub const DEFAULT_COACH_ENDPOINT: &str = "http://localhost:11434/v1";

/// Default suggested model name (any model served by the local endpoint works).
pub const DEFAULT_COACH_MODEL: &str = "qwen2.5-coder:1.5b";

/// Default context window for desktop local model servers
/// (built-in `llama-server` `-c 8192 -np 1 --reasoning off` and external Ollama `num_ctx`).
pub const DEFAULT_COACH_CONTEXT_WINDOW: usize = 8192;

/// Overhead reserved for chat-template role tags and separators.
pub const CHAT_FRAMING_OVERHEAD_TOKENS: usize = 64;

/// Mild output-only frequency penalty sent to local and remote chat-completion
/// engines to discourage degenerate repetition loops without harming Rust syntax.
pub const COACH_FREQUENCY_PENALTY: f32 = 0.05;

/// Shared Coach system intro prepended before the active mode instruction.
pub const COACH_SHARED_INTRO: &str = "You are Coach, a friendly helper inside the Hipparchia editor. Hipparchia is a small Rust creative-coding library, similar to Processing. The person you help is a complete beginner to programming. Keep answers short (about 120 words at most unless they ask for more), plain and kind, and explain any programming word you use. Use only functions from the API card; Hipparchia names use snake_case (stroke_weight, not strokeWeight). Shaders are WGSL, not GLSL. If you are not sure, say so instead of guessing.";

/// Interaction modes in the Coach panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CoachMode {
    /// Short beginner-friendly nudge + reference link; never gives the full fix.
    #[default]
    Hint,
    /// Beginner-friendly explanation of what the error/concept means and why.
    Explain,
    /// Minimal fix as a Rust code block, gated by the editor's own compiler before `[APPLY]`.
    Code,
    /// Free-form user question typed in the Coach input box (labeled `[ASK]`).
    Ask,
}

impl CoachMode {
    /// Diagnostic/action modes shown in the mode selector bar.
    pub const ALL: [CoachMode; 3] = [CoachMode::Hint, CoachMode::Explain, CoachMode::Code];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Hint => "HINT",
            Self::Explain => "EXPLAIN",
            Self::Code => "CODE",
            Self::Ask => "ASK",
        }
    }

    pub const fn system_instruction(self) -> &'static str {
        self.system_instruction_for(true, false)
    }

    /// Returns the mode-specific system instruction tailored to whether the sketch
    /// currently has errors and whether the user asked a specific question.
    pub const fn system_instruction_for(
        self,
        has_errors: bool,
        has_question: bool,
    ) -> &'static str {
        match (self, has_errors, has_question) {
            (Self::Hint, true, _) => {
                "Mode: HINT. Give one short hint so they can fix it themselves: say what is wrong, where to look, and name the right Hipparchia function, enum variant, or Rust term inline (for example `sketch!`, `add_thing`, or `RectMode::Center`), in 1-3 sentences. Cover every error in the diagnostics. Do not write the fixed line or a code block. End with the reference link for the function involved from the Hipparchia Reference pages below."
            }
            (Self::Hint, false, false) => {
                "Mode: HINT. The sketch works, so do not invent bugs. Say that it works in one sentence, then suggest one small, optional thing they could try next with this sketch (an experiment, not a fix), ending with its reference link from the Hipparchia Reference pages below."
            }
            (Self::Hint, false, true) => {
                "Mode: HINT. The sketch compiles with no errors, so do not invent compiler bugs. Give one short hint (1-3 sentences) answering their question and naming the right Hipparchia function or Rust idea inline so they can make the change themselves. Do not write a code block. End with the relevant reference link from the Hipparchia Reference pages below."
            }
            (Self::Explain, true, _) => {
                "Mode: EXPLAIN. Explain what the error(s) mean and why they happen, in 2-4 short sentences of plain prose. Name the exact Hipparchia function, enum variant, or Rust term inline (like `circle`, `f32`, or `&mut self`) and explain it in plain words. No code blocks. End with the reference link for the function involved from the Hipparchia Reference pages below."
            }
            (Self::Explain, false, false) => {
                "Mode: EXPLAIN. The sketch works, so do not invent bugs. Explain how it works in up to 5 short sentences of plain prose: what `setup()` prepares, what `draw()` does each frame, and what makes it move or change. No code blocks."
            }
            (Self::Explain, false, true) => {
                "Mode: EXPLAIN. The sketch compiles with no errors, so do not invent compiler bugs. Answer their question in 2-4 short sentences of plain prose, naming the relevant Hipparchia function or concept inline and explaining it in plain words. No code blocks. End with the relevant reference link from the Hipparchia Reference pages below."
            }
            (Self::Code, true, _) => {
                "Mode: CODE. Fix every error with the smallest possible change. Reply with one sentence saying what you changed and why, then one ```rust code block containing only the changed line(s), exactly as they should appear in the sketch (if multiple lines change, show the smallest block or function that contains all the changes). Say nothing after the closing ```."
            }
            (Self::Code, false, false) => {
                "Mode: CODE. The sketch works, so there is nothing to fix. Reply with only: Nothing to fix - the sketch compiles and runs."
            }
            (Self::Code, false, true) => {
                "Mode: CODE. The sketch compiles with no errors. Make the change or fix their question asks for: reply with one sentence saying what you changed and why, then one ```rust code block containing only the changed line(s) or updated function (combine all changes into that one code block), and say nothing after the closing ```."
            }
            (Self::Ask, _, _) => {
                "Mode: ASK. Answer their question about the sketch directly. Trust their description of what they see on the canvas. If they are not reporting a problem, do not look for one and say plainly that nothing needs fixing. Show code only when they ask for it or it is clearly the best answer, and keep it to the lines that matter. Add a reference link from the Hipparchia Reference pages below when it helps."
            }
        }
    }

    /// Returns one short example reply for this mode variant (dropped before trimming
    /// the sketch when the context budget is tight).
    pub const fn example_reply_for(self, has_errors: bool, has_question: bool) -> &'static str {
        match (self, has_errors, has_question) {
            (Self::Hint, true, _) => {
                "Example reply (for a different error):\nOn line 32, `circle()` expects decimal numbers (`f32`) like `40.0`, while `40` is a whole number. Change the whole-number arguments to decimals.\nReference: https://timrodenbroeker.github.io/hipparchia/reference/circle/"
            }
            (Self::Hint, false, false) => {
                "Example reply:\nYour sketch compiles and runs with no errors. As an optional experiment, you could try adding an outline with `stroke()` to see how it changes the look.\nReference: https://timrodenbroeker.github.io/hipparchia/reference/stroke/"
            }
            (Self::Hint, false, true) => {
                "Example reply (for a different question):\nLook at `fill()` on line 12: Hipparchia uses a single gray level (`0` to `127`) instead of RGB. Try passing one whole number like `100`.\nReference: https://timrodenbroeker.github.io/hipparchia/reference/fill/"
            }
            (Self::Explain, true, _) => {
                "Example reply (for a different error):\nRust treats whole numbers like `40` and decimal numbers (`f32`) like `40.0` as different kinds of values. Processing accepts whole numbers here, but Rust asks you to write a decimal point when `circle()` expects a decimal number. Adding `.0` tells Rust you mean a decimal value.\nReference: https://timrodenbroeker.github.io/hipparchia/reference/circle/"
            }
            (Self::Explain, false, false) => {
                "Example reply:\nYour sketch compiles and runs cleanly. `setup()` runs once at the start to set the canvas size and starting position. Each frame, `draw()` clears the background and draws the circle at its current spot. Updating that position every frame is what makes the circle move."
            }
            (Self::Explain, false, true) => {
                "Example reply (for a different question):\nIn Hipparchia, `fill()` sets the gray shade for shapes drawn after it, from `0` (black) to `127` (white). Calling `fill()` again later replaces the previous shade for the next shapes.\nReference: https://timrodenbroeker.github.io/hipparchia/reference/fill/"
            }
            (Self::Code, true, _) => {
                "Example reply (for a different error):\nChanged `40` to `40.0`, because `circle()` takes decimal numbers (`f32`).\n```rust\ncircle(x, 64.0, 40.0);\n```"
            }
            (Self::Code, false, false) => {
                "Example reply:\nNothing to fix - the sketch compiles and runs."
            }
            (Self::Code, false, true) => {
                "Example reply (for a different request):\nChanged `40` to `40.0`, because `circle()` takes decimal numbers (`f32`).\n```rust\ncircle(x, 64.0, 40.0);\n```"
            }
            (Self::Ask, _, _) => {
                "Example reply:\nYour sketch is working as intended, so nothing needs fixing. `background(127)` draws the white canvas and `fill(0)` draws the black circle as it moves."
            }
        }
    }

    /// Output tokens reserved for the model's reply in each Coach mode.
    pub const fn reserved_output_tokens(self) -> usize {
        match self {
            Self::Hint => 384,
            Self::Explain => 640,
            Self::Code => 1024,
            Self::Ask => 512,
        }
    }
}

/// Conservative token estimator for Rust/WGSL code + English prompts.
///
/// Empirical measurements across Gemma 4, Qwen3.5, Qwen3, Qwen2.5, and Ministral
/// show dense Rust/WGSL prompts tokenize as tightly as ~2.40 bytes/token, so
/// `ceil(bytes / 2)` (2.0 bytes/token) stays safely above real token counts and
/// prevents context-window truncation.
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    text.len().div_ceil(2)
}

/// Maximum estimated prompt tokens allowed for a request given `context_window`
/// and `mode`, leaving room for the reply plus chat-template framing.
pub fn prompt_token_budget(context_window: usize, mode: CoachMode) -> usize {
    let ctx = context_window.max(512);
    let reserve = mode.reserved_output_tokens().min(ctx / 3);
    let framing = CHAT_FRAMING_OVERHEAD_TOKENS.min(ctx / 8);
    ctx.saturating_sub(reserve).saturating_sub(framing).max(128)
}

fn max_bytes_for_tokens(max_tokens: usize) -> usize {
    max_tokens.saturating_mul(2)
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn truncate_to_token_budget(text: &str, max_tokens: usize) -> String {
    if max_tokens == 0 || text.is_empty() {
        return String::new();
    }
    if estimate_tokens(text) <= max_tokens {
        return text.to_string();
    }
    let max_bytes = max_bytes_for_tokens(max_tokens);
    if max_bytes <= 4 {
        let end = floor_char_boundary(text, max_bytes);
        return text[..end].to_string();
    }
    let suffix = "...";
    let limit = max_bytes.saturating_sub(suffix.len()).max(1);
    let end = floor_char_boundary(text, limit);
    let mut cut = &text[..end];
    if let Some(nl) = cut.rfind('\n') {
        if nl >= (limit * 6) / 10 {
            cut = &cut[..nl];
        }
    } else if let Some(sp) = cut.rfind(' ') {
        if sp >= (limit * 7) / 10 {
            cut = &cut[..sp];
        }
    }
    format!("{}{suffix}", cut.trim_end())
}

/// One prior user/assistant exchange stored for follow-up prompt context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoachHistoryTurn {
    pub user: String,
    pub assistant: String,
}

/// Owned OpenAI-format chat message included in an [`AssembledPrompt`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedChatMessage {
    pub role: String,
    pub content: String,
}

/// Inputs used to assemble a grounded Coach chat request.
#[derive(Debug, Clone, Default)]
pub struct CoachPromptContext {
    pub mode: CoachMode,
    pub question: String,
    pub sketch_source: String,
    pub diagnostics: Vec<CompilerDiagnostic>,
    pub focused_diagnostic: Option<CompilerDiagnostic>,
    pub history: Vec<CoachHistoryTurn>,
}

/// Grounded OpenAI-format chat prompt plus the reference docs selected by BM25.
#[derive(Debug, Clone)]
pub struct AssembledPrompt {
    pub mode: CoachMode,
    pub system_prompt: String,
    pub user_prompt: String,
    pub history_messages: Vec<OwnedChatMessage>,
    pub retrieved_docs: Vec<&'static CoachRefDoc>,
    pub context_window: usize,
    pub prompt_budget: usize,
    pub estimated_tokens: usize,
    pub sketch_trimmed: bool,
    pub api_card_trimmed: bool,
    pub example_included: bool,
    pub original_sketch: String,
    pub primary_error_line: Option<usize>,
}

/// Outcome of running the editor's compiler on a CODE-mode suggestion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodeVerifyResult {
    /// Candidate compiled cleanly and is safe to offer via `[APPLY]`.
    Verified { code: String },
    /// No extracted code block built cleanly; `[APPLY]` must stay hidden.
    NoBuildingFix { reason: String },
}

/// Resolves the active Coach engine from saved settings and whether a bundled
/// `llama-server` binary is available in this build.
///
/// Defaults to [`CoachEngine::BuiltIn`] when the bundled binary is present, falls back
/// from [`CoachEngine::BuiltIn`] to [`CoachEngine::External`] when absent (e.g. dev builds),
/// and preserves [`CoachEngine::External`] and [`CoachEngine::CliAgent`] regardless.
pub fn resolve_coach_engine(saved: Option<CoachEngine>, has_bundled_llama: bool) -> CoachEngine {
    match saved {
        Some(CoachEngine::CliAgent) => CoachEngine::CliAgent,
        Some(CoachEngine::External) => CoachEngine::External,
        Some(CoachEngine::BuiltIn) | None => {
            if has_bundled_llama {
                CoachEngine::BuiltIn
            } else {
                CoachEngine::External
            }
        }
    }
}

/// Result of querying `GET <endpoint>/models` on an OpenAI-compatible server.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ServerModelsResult {
    pub models: Vec<String>,
    /// Optional server-reported context window per model ID (tokens).
    pub context_windows: HashMap<String, usize>,
}

/// Optional Cloudflare Access service-token credentials bound to a single normalized
/// remote server host key (`host` or `host:port`).
///
/// Headers are sent ONLY when the target request host matches `host_key`, never
/// followed across redirects, and redacted from [`fmt::Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct CfAccessAuth {
    pub host_key: String,
    pub client_id: String,
    pub client_secret: String,
}

impl fmt::Debug for CfAccessAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CfAccessAuth")
            .field("host_key", &self.host_key)
            .field("client_id", &"[REDACTED]")
            .field("client_secret", &"[REDACTED]")
            .finish()
    }
}

impl CfAccessAuth {
    /// Constructs host-scoped Cloudflare Access credentials if both `client_id`
    /// and `client_secret` are non-empty and free of CR/LF characters.
    pub fn new(host_key: &str, client_id: &str, client_secret: &str) -> Option<Self> {
        let host = host_key.trim().to_ascii_lowercase();
        let id = client_id.trim();
        let secret = client_secret.trim();
        if host.is_empty()
            || id.is_empty()
            || secret.is_empty()
            || id.contains(['\r', '\n'])
            || secret.contains(['\r', '\n'])
        {
            return None;
        }
        Some(Self {
            host_key: host,
            client_id: id.to_string(),
            client_secret: secret.to_string(),
        })
    }

    /// Returns `(client_id, client_secret)` if and only if `target_host_key`
    /// matches this credential's bound host.
    pub fn headers_for_host(&self, target_host_key: &str) -> Option<(&str, &str)> {
        if self.host_key.eq_ignore_ascii_case(target_host_key.trim())
            && !self.client_id.is_empty()
            && !self.client_secret.is_empty()
        {
            Some((&self.client_id, &self.client_secret))
        } else {
            None
        }
    }
}

/// Events emitted from background Coach threads back to the UI thread.
#[derive(Debug)]
pub enum CoachEvent {
    ModelsLoaded {
        endpoint: String,
        result: Result<ServerModelsResult, String>,
    },
    DownloadProgress {
        download_id: u64,
        model_id: String,
        downloaded_bytes: u64,
        total_bytes: u64,
    },
    DownloadFinished {
        download_id: u64,
        model_id: String,
        result: Result<PathBuf, ModelDownloadError>,
    },
    SidecarStarted {
        start_id: u64,
        model_id: String,
        result: Result<SidecarStartOutcome, String>,
    },
    CliProbed {
        probe_id: u64,
        outcome: CliProbeOutcome,
    },
    Delta {
        request_id: u64,
        chunk: String,
    },
    VerifyingCode {
        request_id: u64,
    },
    Finished {
        request_id: u64,
        full_text: String,
        code_verify: Option<CodeVerifyResult>,
    },
    Failed {
        request_id: u64,
        error: String,
    },
    Cancelled {
        request_id: u64,
    },
    /// Live tool-activity line from an agent edit turn (read, checked docs, compiled, ...).
    AgentActivity {
        request_id: u64,
        line: String,
    },
    /// An agent edit turn ended; `staged` is the last proposed edit (built or not).
    AgentFinished {
        request_id: u64,
        full_text: String,
        staged: Option<StagedEdit>,
    },
}

/// Scheme of a validated OpenAI-compatible Coach server URL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointScheme {
    Http,
    Https,
}

impl EndpointScheme {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Http => "http",
            Self::Https => "https",
        }
    }

    pub const fn default_port(self) -> u16 {
        match self {
            Self::Http => 80,
            Self::Https => 443,
        }
    }
}

/// Normalized, validated OpenAI-compatible server endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedEndpoint {
    /// Normalized base URL ending without a trailing slash (defaults to `/v1` when path is empty).
    pub base_url: String,
    pub scheme: EndpointScheme,
    /// Normalized lowercase hostname (without brackets for IPv6).
    pub host: String,
    /// Normalized host key (`host` or `host:port`, with default port omitted and IPv6 bracketed).
    pub host_key: String,
    /// `true` for loopback hosts (`localhost`, `*.localhost`, `127.0.0.0/8`, `::1`).
    pub is_loopback: bool,
}

/// Result of checking whether a server endpoint can be contacted immediately or
/// requires one-time user confirmation for a remote host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EndpointAccessCheck {
    Allowed(ValidatedEndpoint),
    NeedsConfirmation(ValidatedEndpoint),
}

/// Returns the one-time notice shown before sending sketch code to a non-loopback host.
pub fn remote_host_notice(host_key: &str) -> String {
    format!(
        "Your sketch code and questions will be sent to {host_key}. Only use servers you trust."
    )
}

/// Validates any `http://` or `https://` OpenAI-compatible server endpoint URL.
///
/// Bare origins (e.g. `https://ollama.example.com`) are normalized with `/v1` so
/// `GET /v1/models` and `POST /v1/chat/completions` work out of the box.
pub fn validate_server_endpoint(endpoint: &str) -> Result<ValidatedEndpoint, String> {
    let trimmed = endpoint.trim();
    if trimmed.is_empty() {
        return Err("Server endpoint URL cannot be empty.".to_string());
    }
    if trimmed.chars().any(char::is_whitespace) {
        return Err("Server endpoint URL cannot contain whitespace.".to_string());
    }
    if trimmed.contains('?') || trimmed.contains('#') {
        return Err("Server endpoint URL cannot include query strings or fragments.".to_string());
    }

    let (scheme, rest) = if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("http://") {
        (EndpointScheme::Http, &trimmed[7..])
    } else if trimmed.len() >= 8 && trimmed[..8].eq_ignore_ascii_case("https://") {
        (EndpointScheme::Https, &trimmed[8..])
    } else {
        return Err(format!(
            "Only http:// and https:// endpoints are allowed; got '{trimmed}'."
        ));
    };

    let (authority, raw_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return Err("Server endpoint URL is missing a host name.".to_string());
    }
    if authority.contains('@') {
        return Err("Server endpoint URL cannot contain embedded credentials.".to_string());
    }

    let (host, port, is_ipv6) = if let Some(after_open) = authority.strip_prefix('[') {
        let Some((addr, after_close)) = after_open.split_once(']') else {
            return Err("Invalid IPv6 address in server endpoint URL.".to_string());
        };
        if addr.is_empty() || addr.parse::<std::net::Ipv6Addr>().is_err() {
            return Err(format!(
                "Invalid IPv6 host '[{addr}]' in server endpoint URL."
            ));
        }
        let port = if after_close.is_empty() {
            None
        } else if let Some(port_str) = after_close.strip_prefix(':') {
            let p = port_str
                .parse::<u16>()
                .map_err(|_| format!("Invalid port '{port_str}' in server endpoint URL."))?;
            if p == 0 {
                return Err("Port 0 is not valid in server endpoint URL.".to_string());
            }
            Some(p)
        } else {
            return Err(format!(
                "Invalid authority '{authority}' in server endpoint URL."
            ));
        };
        (addr.to_ascii_lowercase(), port, true)
    } else {
        let (raw_host, port) = if let Some((h, port_str)) = authority.rsplit_once(':') {
            if h.contains(':') {
                return Err(format!(
                    "IPv6 hosts must be wrapped in brackets (e.g. http://[::1]:11434/v1); got '{authority}'."
                ));
            }
            let p = port_str
                .parse::<u16>()
                .map_err(|_| format!("Invalid port '{port_str}' in server endpoint URL."))?;
            if p == 0 {
                return Err("Port 0 is not valid in server endpoint URL.".to_string());
            }
            (h, Some(p))
        } else {
            (authority, None)
        };

        let host_lower = raw_host.to_ascii_lowercase();
        if host_lower.is_empty()
            || !host_lower
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
            || host_lower.starts_with('.')
            || host_lower.starts_with('-')
            || host_lower.contains("..")
        {
            return Err(format!("Invalid host '{raw_host}' in server endpoint URL."));
        }
        (host_lower, port, false)
    };

    let is_loopback = is_loopback_host(&host);
    let normalized_port = port.filter(|&p| p != scheme.default_port());
    let host_display = if is_ipv6 {
        format!("[{host}]")
    } else {
        host.clone()
    };
    let host_key = match normalized_port {
        Some(p) => format!("{host_display}:{p}"),
        None => host_display,
    };

    let trimmed_path = raw_path.trim_end_matches('/');
    let normalized_path = if trimmed_path.is_empty() {
        "/v1"
    } else {
        trimmed_path
    };
    let base_url = format!("{}://{host_key}{normalized_path}", scheme.as_str());

    Ok(ValidatedEndpoint {
        base_url,
        scheme,
        host,
        host_key,
        is_loopback,
    })
}

/// Returns `true` when `host` (lowercase, without brackets) refers to the local loopback interface.
pub fn is_loopback_host(host: &str) -> bool {
    let clean = host
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if clean == "localhost" || clean.ends_with(".localhost") {
        return true;
    }
    clean.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Returns `true` when `endpoint` parses cleanly as a loopback endpoint.
pub fn is_loopback_endpoint(endpoint: &str) -> bool {
    validate_server_endpoint(endpoint).is_ok_and(|v| v.is_loopback)
}

/// Checks whether `endpoint` can be contacted immediately (loopback or already in `trusted_hosts`)
/// or requires a one-time user confirmation for its host.
pub fn check_server_endpoint_access(
    endpoint: &str,
    trusted_hosts: &HashSet<String>,
) -> Result<EndpointAccessCheck, String> {
    let validated = validate_server_endpoint(endpoint)?;
    if validated.is_loopback || trusted_hosts.contains(&validated.host_key) {
        Ok(EndpointAccessCheck::Allowed(validated))
    } else {
        Ok(EndpointAccessCheck::NeedsConfirmation(validated))
    }
}

/// Validates that `endpoint` points strictly to a localhost / loopback HTTP server.
pub fn validate_local_endpoint(endpoint: &str) -> Result<String, String> {
    let validated = validate_server_endpoint(endpoint)?;
    if validated.scheme != EndpointScheme::Http {
        return Err(format!(
            "Only local http:// endpoints (localhost, 127.0.0.1, [::1]) are allowed; got '{}'.",
            endpoint.trim()
        ));
    }
    if !validated.is_loopback {
        return Err(format!(
            "Refusing to send sketch code to non-local host '{}'. Configure a localhost server (e.g. {DEFAULT_COACH_ENDPOINT}).",
            validated.host
        ));
    }
    Ok(validated.base_url)
}

/// Short TCP/TLS connect timeout for chat completion requests.
pub const CHAT_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// Timeout for writing HTTP request headers on a chat completion request.
pub const CHAT_SEND_REQUEST_TIMEOUT: Duration = Duration::from_secs(15);
/// Timeout for writing the JSON prompt body on a chat completion request.
pub const CHAT_SEND_BODY_TIMEOUT: Duration = Duration::from_secs(30);
/// Generous wait for response headers / first token so slow CPU prefills of an 8K
/// context are not killed prematurely (the user can cancel anytime with `[STOP]`).
pub const CHAT_FIRST_TOKEN_TIMEOUT: Duration = Duration::from_secs(600);
/// Generous per-read timeout between streamed chunks (resets on every read; no global cap).
pub const CHAT_PER_READ_TIMEOUT: Duration = Duration::from_secs(600);

/// Formats an unexpected built-in sidecar exit report into a raw error string whose
/// exit status/signal and stderr tail are surfaced under `[DETAILS]`.
pub fn format_builtin_sidecar_exit_error(
    report: &SidecarExitReport,
    transport_detail: Option<&str>,
) -> String {
    let mut out = format!(
        "Built-in llama-server exited unexpectedly ({}).",
        report.status_summary
    );
    if let Some(detail) = transport_detail.map(str::trim).filter(|s| !s.is_empty()) {
        out.push_str("\nRequest error: ");
        out.push_str(detail);
    }
    let stderr = report.stderr_tail.trim();
    if !stderr.is_empty() {
        out.push_str("\nRecent llama-server stderr:\n");
        out.push_str(stderr);
    }
    out
}

/// Plain user-facing Coach error summary paired with optional raw details.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoachErrorDisplay {
    pub summary: String,
    pub details: Option<String>,
}

/// Maps raw server / engine errors into a short plain message while
/// preserving the raw error string for the expandable details section.
///
/// Engine-aware: failures on [`CoachEngine::BuiltIn`] never instruct the user to
/// start Ollama, LM Studio, or an external `llama-server`.
pub fn format_coach_error(raw: &str, engine: CoachEngine) -> CoachErrorDisplay {
    let details_trimmed = raw.trim();
    let lower = details_trimmed.to_ascii_lowercase();

    let summary = if engine == CoachEngine::CliAgent {
        if lower.contains("opt-in required") {
            "Confirm the CLI Agent cloud/external notice before sending a request."
        } else if lower.contains("was not found")
            || lower.contains("not installed")
            || lower.contains("no such file")
        {
            "The selected CLI agent binary was not found on this computer. Install it or click [BROWSE] in [CFG]."
        } else if lower.contains("not signed in")
            || lower.contains("not logged in")
            || lower.contains("auth_required")
            || lower.contains("unauthorized")
            || lower.contains("invalid api key")
            || lower.contains("http 401")
        {
            if lower.contains("claude") {
                "Claude Code is not signed in. Run `claude auth login` in your terminal, then click [RETRY]."
            } else if lower.contains("opencode") {
                "OpenCode is not signed in or has no configured provider. Run `opencode auth login` (or configure ~/.config/opencode), then click [RETRY]."
            } else if lower.contains("vibe") || lower.contains("mistral") {
                "Mistral Vibe is not authenticated. Run `vibe --setup` or set MISTRAL_API_KEY, then click [RETRY]."
            } else {
                "The CLI agent is not signed in. Sign in from your terminal, then click [RETRY]."
            }
        } else if lower.contains("rate or usage limit")
            || lower.contains("rate limit")
            || lower.contains("rate_limit")
            || lower.contains("usage limit")
            || lower.contains("quota")
            || lower.contains("429")
        {
            "The CLI agent reached a rate or usage limit. Wait a moment, switch models in [CFG], or try another engine."
        } else if lower.contains("timed out") || lower.contains("timeout") {
            "The CLI agent timed out before finishing its reply. Click [RETRY] or switch models in [CFG]."
        } else if lower.contains("unexpected response format") {
            "The CLI agent returned an unexpected output format. Check [DETAILS] or update the CLI tool."
        } else {
            "The CLI agent returned an error. Expand [DETAILS] for exit status and stderr output, or click [RETRY]."
        }
    } else if engine == CoachEngine::BuiltIn {
        if lower.contains("confirmation required before sending sketch code")
            || lower.contains("refusing to send sketch code")
            || lower.contains("only http:// and https://")
            || lower.contains("only local http://")
            || lower.contains("cannot be empty")
            || lower.contains("cannot contain")
            || lower.contains("cannot include")
            || lower.contains("missing a host")
            || lower.contains("invalid host")
            || lower.contains("invalid port")
            || lower.contains("invalid ipv6")
            || lower.contains("ipv6 hosts must be wrapped")
        {
            details_trimmed
        } else if lower.contains("built-in llama-server exited unexpectedly")
            || lower.contains("built-in engine stopped unexpectedly")
        {
            "The built-in engine stopped unexpectedly (possibly out of memory or a graphics driver error). Try a smaller model or click [RETRY ENGINE]."
        } else if lower.contains("built-in engine is not running") {
            "The built-in engine is not running yet. Wait for it to finish starting or click [RETRY ENGINE]."
        } else if lower.contains("contextwindowsizeexceedederror")
            || lower.contains("context window size")
            || lower.contains("exceeds the available context")
            || lower.contains("maximum context length")
            || lower.contains("prompt is too long")
            || lower.contains("too many tokens")
            || lower.contains("n_ctx")
        {
            "This request is too large for the current model's context window. Try a shorter question or switch to HINT mode."
        } else if lower.contains("out of memory")
            || lower.contains("oom")
            || lower.contains("allocation failed")
            || lower.contains("device lost")
        {
            "The built-in model ran out of memory for this request. Try a smaller model or shorter sketch."
        } else if lower.contains("timed out") || lower.contains("timeout") {
            "The built-in model took too long to respond on this computer. Try a smaller model (such as Gemma 4 E2B or Ministral 3 3B) or a shorter question."
        } else if lower.contains("built-in engine at")
            || lower.contains("no local model server reachable")
            || lower.contains("no remote model server reachable")
            || lower.contains("cannot reach")
            || lower.contains("connection refused")
            || lower.contains("connection reset")
            || lower.contains("unexpected eof")
            || lower.contains("broken pipe")
            || lower.contains("stream interrupted")
            || lower.contains("stream read error")
            || lower.contains("dns failed")
            || lower.contains("no route to host")
            || lower.contains("host unreachable")
            || lower.contains("network unreachable")
        {
            "The built-in engine stopped responding (possibly out of memory or a graphics driver error). Try a smaller model or click [RETRY ENGINE]."
        } else if lower.contains("http 404")
            || (lower.contains("model") && lower.contains("not found"))
            || lower.contains("no model selected")
        {
            "The selected built-in model is not loaded. Click [RETRY ENGINE] or pick another model in [CFG]."
        } else if lower.contains("reasoning tokens") {
            "The built-in model spent its reply on hidden reasoning tokens and produced no visible answer. Try a shorter question or switch models."
        } else {
            "The built-in engine returned an error. Try a smaller model or click [RETRY ENGINE]."
        }
    } else if lower.contains("confirmation required before sending sketch code")
        || lower.contains("refusing to send sketch code")
        || lower.contains("only http:// and https://")
        || lower.contains("only local http://")
        || lower.contains("cannot be empty")
        || lower.contains("cannot contain")
        || lower.contains("cannot include")
        || lower.contains("missing a host")
        || lower.contains("invalid host")
        || lower.contains("invalid port")
        || lower.contains("invalid ipv6")
        || lower.contains("ipv6 hosts must be wrapped")
    {
        details_trimmed
    } else if lower.contains("contextwindowsizeexceedederror")
        || lower.contains("context window size")
        || lower.contains("exceeds the available context")
        || lower.contains("maximum context length")
        || lower.contains("prompt is too long")
        || lower.contains("too many tokens")
        || lower.contains("n_ctx")
    {
        "This request is too large for the current model's context window. Try a shorter question, switch to HINT mode, or increase the server's context size."
    } else if lower.contains("http 401")
        || lower.contains("http 403")
        || lower.contains("cloudflare access")
        || lower.contains("cloudflareaccess.com")
        || lower.contains("cf-access")
        || lower.contains("authentication gate")
    {
        "The server refused the connection (HTTP 401/403). If it is behind Cloudflare Access, allow your IP or add a service token."
    } else if lower.contains("tls error")
        || lower.contains("tls handshake")
        || lower.contains("certificate")
        || lower.contains("unknownissuer")
        || lower.contains("unknown issuer")
        || lower.contains("notvalidforname")
        || lower.contains("badcertificate")
        || lower.contains("invalid peer")
        || lower.contains("rustls")
        || lower.contains("ssl")
    {
        "TLS connection to the model server failed. Check the server's HTTPS certificate and URL, then click [RETRY]."
    } else if lower.contains("cannot reach remote model server")
        || lower.contains("no remote model server reachable")
    {
        "Cannot reach the remote model server. Check the URL, that the server is running, and your network connection, then click [RETRY]."
    } else if lower.contains("no local model server reachable") {
        "Cannot reach the local model server. Start Ollama, LM Studio, or llama-server, then click [RETRY]."
    } else if lower.contains("connection refused")
        || lower.contains("timed out")
        || lower.contains("timeout")
        || lower.contains("dns failed")
        || lower.contains("no route to host")
        || lower.contains("host unreachable")
        || lower.contains("network unreachable")
    {
        if lower.contains("https://") || lower.contains("remote") {
            "Cannot reach the remote model server. Check the URL, that the server is running, and your network connection, then click [RETRY]."
        } else {
            "Cannot reach the local model server. Start Ollama, LM Studio, or llama-server, then click [RETRY]."
        }
    } else if lower.contains("out of memory")
        || lower.contains("oom")
        || lower.contains("allocation failed")
        || lower.contains("device lost")
    {
        "The model ran out of memory for this request. Try a smaller model or shorter sketch."
    } else if lower.contains("http 404")
        || (lower.contains("model") && lower.contains("not found"))
        || lower.contains("no model selected")
    {
        "The selected model was not found on the server. Check that it is pulled/loaded and click [REFRESH]."
    } else if lower.contains("reasoning tokens") {
        "The model spent its reply on hidden reasoning tokens and produced no visible answer. Disable thinking/reasoning on your server or increase its context size."
    } else {
        "The model server returned an error. Check your server or switch models."
    };

    let details = if details_trimmed.is_empty() || details_trimmed == summary {
        None
    } else {
        Some(details_trimmed.to_string())
    };

    CoachErrorDisplay {
        summary: summary.to_string(),
        details,
    }
}

fn trim_dangling_lead_in_line(line: &str) -> Option<String> {
    let trimmed = line.trim_end();
    if !trimmed.ends_with(':') {
        return Some(line.to_string());
    }
    let bytes = trimmed.as_bytes();
    let mut last_sentence_end: Option<usize> = None;
    for i in 0..bytes.len().saturating_sub(1) {
        if matches!(bytes[i], b'.' | b'!' | b'?') && bytes[i + 1].is_ascii_whitespace() {
            last_sentence_end = Some(i);
        }
    }
    if let Some(idx) = last_sentence_end {
        let kept = trimmed[..=idx].trim_end();
        if !kept.is_empty() {
            return Some(kept.to_string());
        }
    }
    None
}

fn parse_line_number_token(tok: &str) -> Option<usize> {
    let base = tok.trim().split(':').next().unwrap_or("").trim();
    let num = base.parse::<usize>().ok()?;
    (num >= 1).then_some(num)
}

fn parse_replace_directive(line: &str) -> Option<(usize, usize)> {
    let trimmed = line
        .trim()
        .trim_end_matches(':')
        .trim()
        .trim_matches('`')
        .trim();
    let rest = if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("replace") {
        trimmed[7..].trim()
    } else {
        return None;
    };
    let rest = if rest.len() >= 5 && rest[..5].eq_ignore_ascii_case("lines") {
        rest[5..].trim()
    } else if rest.len() >= 4 && rest[..4].eq_ignore_ascii_case("line") {
        rest[4..].trim()
    } else {
        rest
    };
    if rest.is_empty() {
        return None;
    }
    if let Some(single) = parse_line_number_token(rest) {
        return Some((single, single));
    }
    for sep in ["...", "..=", "..", "-", " to ", " TO "] {
        if let Some((a, b)) = rest.split_once(sep) {
            let start = parse_line_number_token(a)?;
            let end = parse_line_number_token(b)?;
            if end >= start {
                return Some((start, end));
            }
        }
    }
    None
}

fn normalize_inline_fences(text: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    for line in text.lines() {
        if let Some(fence_idx) = line.find("```") {
            if fence_idx > 0 {
                let before = line[..fence_idx].trim_end();
                if !before.is_empty() {
                    out.push(before.to_string());
                }
                out.push(line[fence_idx..].to_string());
                continue;
            }
        }
        out.push(line.to_string());
    }
    out.join("\n")
}

/// Strips fenced code blocks from EXPLAIN mode output while preserving prose
/// and inline backtick identifiers. Drops dangling lead-in lines ending with `:`
/// that immediately announced a removed code block, as well as `REPLACE` headers.
pub fn strip_code_blocks_for_explain(text: &str) -> String {
    let without_think = split_thinking_output(text, false).answer;
    let normalized = normalize_inline_fences(&without_think);
    let mut out: Vec<String> = Vec::new();
    let mut in_fence = false;
    for line in normalized.lines() {
        if line.trim_start().starts_with("```") {
            if !in_fence {
                while out.last().is_some_and(|l| l.trim().is_empty()) {
                    out.pop();
                }
                while out
                    .last()
                    .is_some_and(|l| parse_replace_directive(l).is_some())
                {
                    out.pop();
                    while out.last().is_some_and(|l| l.trim().is_empty()) {
                        out.pop();
                    }
                }
                if let Some(prev) = out.pop() {
                    if let Some(cleaned) = trim_dangling_lead_in_line(&prev) {
                        out.push(cleaned);
                    }
                }
            }
            in_fence = !in_fence;
            continue;
        }
        if !in_fence {
            if parse_replace_directive(line).is_some() {
                continue;
            }
            out.push(line.to_string());
        }
    }
    let joined = out.join("\n");
    let mut collapsed = String::with_capacity(joined.len());
    let mut blank_run = 0usize;
    for line in joined.lines() {
        if line.trim().is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !collapsed.is_empty() {
                collapsed.push('\n');
            }
        } else {
            if !collapsed.is_empty() {
                collapsed.push('\n');
            }
            collapsed.push_str(line);
            blank_run = 0;
        }
    }
    collapsed.trim().to_string()
}

/// Formats an EXPLAIN response as prose-only text.
pub fn format_explain_response(raw: &str, finished: bool) -> String {
    let cleaned = split_thinking_output(raw, !finished).answer;
    let stripped = strip_code_blocks_for_explain(&cleaned);
    if stripped.is_empty() && finished && !cleaned.trim().is_empty() {
        return "The model returned only a code block instead of an explanation. Switch to CODE mode to see a suggested fix.".to_string();
    }
    stripped
}

fn hint_block_is_allowed_one_liner(body_lines: &[&str]) -> bool {
    let non_empty: Vec<&str> = body_lines
        .iter()
        .copied()
        .filter(|l| !l.trim().is_empty())
        .collect();
    if non_empty.len() != 1 {
        return false;
    }
    let line = non_empty[0].trim();
    if line.len() > 140 {
        return false;
    }
    !(line.contains("use hipparchia::prelude::*")
        || line.contains("sketch!(")
        || line.starts_with("impl ")
        || line.starts_with("struct ")
        || line.starts_with("fn draw")
        || line.starts_with("fn setup"))
}

fn drop_preceding_fence_lead_in(out: &mut Vec<String>) {
    while out.last().is_some_and(|l| l.trim().is_empty()) {
        out.pop();
    }
    while out
        .last()
        .is_some_and(|l| parse_replace_directive(l).is_some())
    {
        out.pop();
        while out.last().is_some_and(|l| l.trim().is_empty()) {
            out.pop();
        }
    }
    if let Some(prev) = out.pop() {
        if let Some(cleaned) = trim_dangling_lead_in_line(&prev) {
            out.push(cleaned);
        }
    }
}

/// Strips multi-line / full-sketch fenced code blocks from HINT mode output,
/// keeping at most a single concise one-line snippet (and hiding unclosed
/// fences while streaming).
pub fn strip_long_code_blocks_for_hint(text: &str) -> String {
    let normalized = normalize_inline_fences(text);
    let lines: Vec<&str> = normalized.lines().collect();
    let mut out: Vec<String> = Vec::new();
    let mut kept_snippet = false;
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        if line.trim_start().starts_with("```") {
            let open_line = line;
            i += 1;
            let mut body: Vec<&str> = Vec::new();
            let mut closed = false;
            while i < lines.len() {
                if lines[i].trim_start().starts_with("```") {
                    closed = true;
                    i += 1;
                    break;
                }
                body.push(lines[i]);
                i += 1;
            }
            if closed && !kept_snippet && hint_block_is_allowed_one_liner(&body) {
                kept_snippet = true;
                out.push(open_line.to_string());
                for b in body {
                    out.push(b.to_string());
                }
                out.push("```".to_string());
            } else {
                drop_preceding_fence_lead_in(&mut out);
            }
            continue;
        }
        if parse_replace_directive(line).is_some() {
            i += 1;
            continue;
        }
        out.push(line.to_string());
        i += 1;
    }

    let joined = out.join("\n");
    let mut collapsed = String::with_capacity(joined.len());
    let mut blank_run = 0usize;
    for line in joined.lines() {
        if line.trim().is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !collapsed.is_empty() {
                collapsed.push('\n');
            }
        } else {
            if !collapsed.is_empty() {
                collapsed.push('\n');
            }
            collapsed.push_str(line);
            blank_run = 0;
        }
    }
    collapsed.trim().to_string()
}

/// Formats a HINT response, stripping `<think>` blocks and any full/multi-line
/// fenced code blocks so HINT mode never dumps a full solution sketch.
pub fn format_hint_response(raw: &str, finished: bool) -> String {
    let cleaned = split_thinking_output(raw, !finished).answer;
    let stripped = strip_long_code_blocks_for_hint(&cleaned);
    if stripped.is_empty() && finished && !cleaned.trim().is_empty() {
        return "The model returned a full code block instead of a short hint. Switch to CODE mode to see a suggested fix.".to_string();
    }
    stripped
}

/// Extracts a short prose rationale from a CODE response (stripping `<think>` blocks,
/// fenced code blocks, and `REPLACE` headers) so failed CODE attempts never dump
/// whole-file listings.
pub fn format_code_rationale(raw: &str) -> String {
    format_code_rationale_with_state(raw, true)
}

/// Streaming-aware variant of [`format_code_rationale`].
pub fn format_code_rationale_with_state(raw: &str, finished: bool) -> String {
    let cleaned = split_thinking_output(raw, !finished).answer;
    let stripped = strip_code_blocks_for_explain(&cleaned);
    if stripped.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = stripped.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() <= 3 {
        stripped
    } else {
        lines[..3].join("\n")
    }
}

/// Line classification in a unified-style monochrome diff hunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffLineKind {
    Context,
    Del,
    Add,
}

/// A single line inside a [`DiffHunk`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffLine {
    pub kind: DiffLineKind,
    pub text: String,
}

/// A contiguous changed region with surrounding unchanged context lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffHunk {
    pub header: String,
    pub old_start: usize,
    pub old_count: usize,
    pub new_start: usize,
    pub new_count: usize,
    pub lines: Vec<DiffLine>,
}

/// Display data for a verified CODE fix: brief prose plus changed hunks only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeDiffSummary {
    pub prose: String,
    pub hunks: Vec<DiffHunk>,
    pub diff_text: String,
}

fn split_lines_for_diff(source: &str) -> Vec<&str> {
    let trimmed = source.strip_suffix('\n').unwrap_or(source);
    let trimmed = trimmed.strip_suffix('\r').unwrap_or(trimmed);
    if trimmed.is_empty() && source.is_empty() {
        return Vec::new();
    }
    trimmed
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect()
}

/// Computes minimal unified-style line diff hunks between `original` and
/// `updated` with `context_lines` unchanged lines around each change.
pub fn compute_line_diff(original: &str, updated: &str, context_lines: usize) -> Vec<DiffHunk> {
    let a = split_lines_for_diff(original);
    let b = split_lines_for_diff(updated);

    let mut prefix = 0usize;
    while prefix < a.len() && prefix < b.len() && a[prefix] == b[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < a.len() - prefix
        && suffix < b.len() - prefix
        && a[a.len() - 1 - suffix] == b[b.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let a_mid = &a[prefix..a.len() - suffix];
    let b_mid = &b[prefix..b.len() - suffix];
    if a_mid.is_empty() && b_mid.is_empty() {
        return Vec::new();
    }

    struct Op<'a> {
        kind: DiffLineKind,
        text: &'a str,
        old_line: usize,
        new_line: usize,
    }

    let mut ops: Vec<Op<'_>> = Vec::with_capacity(a.len() + b.len());
    for (idx, &line) in a[..prefix].iter().enumerate() {
        ops.push(Op {
            kind: DiffLineKind::Context,
            text: line,
            old_line: idx + 1,
            new_line: idx + 1,
        });
    }

    let m = a_mid.len();
    let n = b_mid.len();
    if m.saturating_mul(n) <= 600_000 {
        let cols = n + 1;
        let mut dp = vec![0u32; (m + 1) * cols];
        for i in (0..m).rev() {
            let row = i * cols;
            let next_row = (i + 1) * cols;
            for j in (0..n).rev() {
                if a_mid[i] == b_mid[j] {
                    dp[row + j] = dp[next_row + j + 1] + 1;
                } else {
                    dp[row + j] = dp[next_row + j].max(dp[row + j + 1]);
                }
            }
        }
        let mut i = 0usize;
        let mut j = 0usize;
        while i < m && j < n {
            if a_mid[i] == b_mid[j] {
                ops.push(Op {
                    kind: DiffLineKind::Context,
                    text: a_mid[i],
                    old_line: prefix + i + 1,
                    new_line: prefix + j + 1,
                });
                i += 1;
                j += 1;
            } else if dp[(i + 1) * cols + j] >= dp[i * cols + (j + 1)] {
                ops.push(Op {
                    kind: DiffLineKind::Del,
                    text: a_mid[i],
                    old_line: prefix + i + 1,
                    new_line: prefix + j + 1,
                });
                i += 1;
            } else {
                ops.push(Op {
                    kind: DiffLineKind::Add,
                    text: b_mid[j],
                    old_line: prefix + i + 1,
                    new_line: prefix + j + 1,
                });
                j += 1;
            }
        }
        while i < m {
            ops.push(Op {
                kind: DiffLineKind::Del,
                text: a_mid[i],
                old_line: prefix + i + 1,
                new_line: prefix + j + 1,
            });
            i += 1;
        }
        while j < n {
            ops.push(Op {
                kind: DiffLineKind::Add,
                text: b_mid[j],
                old_line: prefix + i + 1,
                new_line: prefix + j + 1,
            });
            j += 1;
        }
    } else {
        for (i, &line) in a_mid.iter().enumerate() {
            ops.push(Op {
                kind: DiffLineKind::Del,
                text: line,
                old_line: prefix + i + 1,
                new_line: prefix + 1,
            });
        }
        for (j, &line) in b_mid.iter().enumerate() {
            ops.push(Op {
                kind: DiffLineKind::Add,
                text: line,
                old_line: prefix + m + 1,
                new_line: prefix + j + 1,
            });
        }
    }

    for k in 0..suffix {
        let old_idx = a.len() - suffix + k;
        let new_idx = b.len() - suffix + k;
        ops.push(Op {
            kind: DiffLineKind::Context,
            text: a[old_idx],
            old_line: old_idx + 1,
            new_line: new_idx + 1,
        });
    }

    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for (idx, op) in ops.iter().enumerate() {
        if op.kind == DiffLineKind::Context {
            continue;
        }
        let start = idx.saturating_sub(context_lines);
        let end = (idx + context_lines).min(ops.len().saturating_sub(1));
        if let Some(last) = ranges.last_mut() {
            if start <= last.1 + 1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        ranges.push((start, end));
    }

    ranges
        .into_iter()
        .map(|(start, end)| {
            let slice = &ops[start..=end];
            let old_start = slice.first().map(|o| o.old_line).unwrap_or(1);
            let new_start = slice.first().map(|o| o.new_line).unwrap_or(1);
            let mut old_count = 0usize;
            let mut new_count = 0usize;
            let lines = slice
                .iter()
                .map(|op| {
                    if op.kind != DiffLineKind::Add {
                        old_count += 1;
                    }
                    if op.kind != DiffLineKind::Del {
                        new_count += 1;
                    }
                    DiffLine {
                        kind: op.kind,
                        text: op.text.to_string(),
                    }
                })
                .collect();
            let header = format!("@@ -{old_start},{old_count} +{new_start},{new_count} @@");
            DiffHunk {
                header,
                old_start,
                old_count,
                new_start,
                new_count,
                lines,
            }
        })
        .collect()
}

/// Renders diff hunks as monochrome unified diff text (`+`, `-`, ` ` markers).
pub fn format_line_diff(hunks: &[DiffHunk]) -> String {
    if hunks.is_empty() {
        return "(No lines changed.)".to_string();
    }
    let mut out = Vec::new();
    for h in hunks {
        out.push(h.header.clone());
        for l in &h.lines {
            let marker = match l.kind {
                DiffLineKind::Add => '+',
                DiffLineKind::Del => '-',
                DiffLineKind::Context => ' ',
            };
            out.push(format!("{marker}{}", l.text));
        }
    }
    out.join("\n")
}

/// Builds the CODE-mode display summary: brief prose outside the code block
/// plus only the changed hunks between `original_source` and `verified_code`.
pub fn format_code_diff_summary(
    raw_response: &str,
    original_source: &str,
    verified_code: &str,
    context_lines: usize,
) -> CodeDiffSummary {
    let prose = strip_code_blocks_for_explain(raw_response);
    let hunks = compute_line_diff(original_source, verified_code, context_lines);
    let diff_text = format_line_diff(&hunks);
    CodeDiffSummary {
        prose,
        hunks,
        diff_text,
    }
}

/// Tokenizes text for BM25 indexing and querying (splits identifiers on punctuation,
/// `snake_case`, and `CamelCase` while retaining full compound tokens and skipping
/// pure numeric literals).
pub fn tokenize_bm25(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();

    let flush = |word: &mut String, out: &mut Vec<String>| {
        if word.is_empty() {
            return;
        }
        if word.bytes().all(|b| b.is_ascii_digit()) {
            word.clear();
            return;
        }
        let lower = word.to_ascii_lowercase();
        if lower.len() >= 2 && !is_stopword(&lower) {
            out.push(lower.clone());
        }
        // Also add snake_case sub-parts (e.g. `rect_mode` -> `rect`, `mode`).
        if lower.contains('_') {
            for part in lower.split('_') {
                if part.len() >= 2
                    && !part.bytes().all(|b| b.is_ascii_digit())
                    && !is_stopword(part)
                {
                    out.push(part.to_string());
                }
            }
        }
        // Also add CamelCase -> snake_case compound & sub-parts
        // (e.g. `strokeWeight` -> `stroke_weight`, `stroke`, `weight`).
        let camel_parts = split_camel_case(word);
        if camel_parts.len() > 1 {
            let snake = camel_parts
                .iter()
                .map(|p| p.to_ascii_lowercase())
                .collect::<Vec<_>>()
                .join("_");
            if snake.len() >= 2 && !is_stopword(&snake) && snake != lower {
                out.push(snake);
            }
            for part in camel_parts {
                let p = part.to_ascii_lowercase();
                if p.len() >= 2
                    && !p.bytes().all(|b| b.is_ascii_digit())
                    && !is_stopword(&p)
                    && p != lower
                {
                    out.push(p);
                }
            }
        }
        word.clear();
    };

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            current.push(ch);
        } else {
            flush(&mut current, &mut tokens);
        }
    }
    flush(&mut current, &mut tokens);
    tokens
}

fn light_query_stems(tok: &str) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(base) = tok.strip_suffix("ing") {
        if tok.len() > 5 {
            out.push(base.to_string());
            out.push(format!("{base}e"));
            let bytes = base.as_bytes();
            if bytes.len() >= 3 && bytes[bytes.len() - 1] == bytes[bytes.len() - 2] {
                out.push(base[..base.len() - 1].to_string());
            }
        }
    } else if let Some(base) = tok.strip_suffix("ed") {
        if tok.len() > 4 {
            out.push(base.to_string());
            out.push(format!("{base}e"));
        }
    } else if let Some(base) = tok.strip_suffix('s') {
        if tok.len() > 5 && !tok.ends_with("ss") {
            out.push(base.to_string());
        }
    }
    out
}

fn split_camel_case(word: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut prev_lower = false;
    for ch in word.chars() {
        if ch.is_ascii_uppercase() && prev_lower && !cur.is_empty() {
            parts.push(std::mem::take(&mut cur));
        }
        prev_lower = ch.is_ascii_lowercase();
        cur.push(ch);
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

fn is_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the"
            | "and"
            | "for"
            | "with"
            | "that"
            | "this"
            | "from"
            | "into"
            | "your"
            | "have"
            | "are"
            | "not"
            | "but"
            | "you"
            | "can"
            | "use"
            | "how"
            | "why"
            | "what"
            | "does"
            | "when"
            | "found"
            | "expected"
            | "error"
            | "warning"
            | "help"
            | "note"
            | "line"
            | "src"
            | "rs"
            | "is"
            | "to"
            | "in"
            | "of"
            | "on"
            | "or"
            | "as"
            | "at"
            | "by"
            | "be"
            | "do"
            | "if"
            | "it"
            | "my"
            | "so"
            | "an"
            | "we"
            | "me"
            | "us"
            | "up"
            | "am"
            | "was"
            | "has"
            | "had"
            | "its"
    )
}

/// Retrieves the top `top_k` Hipparchia reference pages using Okapi BM25.
pub fn retrieve_reference_docs(query: &str, top_k: usize) -> Vec<&'static CoachRefDoc> {
    retrieve_reference_docs_with_priority(query, &HashSet::new(), top_k)
}

/// Result of the agent `lookup_hipparchia_docs` tool.
#[derive(Debug, Clone)]
pub struct DocsLookup {
    /// API card lines relevant to the query (always includes the card's rules header).
    pub api_card: String,
    /// BM25-ranked reference pages.
    pub docs: Vec<&'static CoachRefDoc>,
}

impl DocsLookup {
    /// Plain-text tool result: API card excerpt followed by the reference pages.
    pub fn to_text(&self) -> String {
        let mut out = self.api_card.clone();
        if self.docs.is_empty() {
            out.push_str("\n\nNo matching reference pages.");
        } else {
            out.push_str("\n\nRelevant Hipparchia Reference pages:\n");
            for doc in &self.docs {
                out.push_str(&format_ref_doc_full(doc));
                out.push('\n');
            }
        }
        out
    }
}

/// Docs lookup used by agent mode: the existing `COACH_API_CARD` (trimmed to the query's
/// identifiers) plus the same BM25 reference retrieval the Coach prompt uses.
///
/// Kept behind this one function so the retrieval can be improved later without touching
/// the agent tool server.
pub fn lookup_hipparchia_docs(query: &str) -> DocsLookup {
    const LOOKUP_CARD_BUDGET_TOKENS: usize = 1200;
    const LOOKUP_TOP_K: usize = 3;
    let mut idents = HashSet::new();
    collect_identifiers(query, &mut idents);
    DocsLookup {
        api_card: build_trimmed_api_card(&idents, LOOKUP_CARD_BUDGET_TOKENS),
        docs: retrieve_reference_docs(query, LOOKUP_TOP_K),
    }
}

/// Retrieves the top `top_k` Hipparchia reference pages using Okapi BM25 over
/// the generated `COACH_REFERENCE_DOCS` catalogue, giving an extra boost to
/// exact symbol matches from `priority_idents` (such as identifiers appearing
/// in diagnostics or on the failing source line).
pub fn retrieve_reference_docs_with_priority(
    query: &str,
    priority_idents: &HashSet<String>,
    top_k: usize,
) -> Vec<&'static CoachRefDoc> {
    if top_k == 0 || COACH_REFERENCE_DOCS.is_empty() {
        return Vec::new();
    }

    // Expand query with light domain hints for common Rust/WGSL diagnostics.
    let mut expanded_query = query.to_string();
    let lower_q = query.to_ascii_lowercase();
    let mut extra_priority: HashSet<String> = priority_idents.clone();
    if lower_q.contains("e0601") || lower_q.contains("main` function not found") {
        expanded_query.push_str(" sketch entry point");
        extra_priority.insert("sketch".to_string());
    }
    if lower_q.contains("wgsl") || lower_q.contains("fn shade") || lower_q.contains("shader") {
        expanded_query.push_str(" uniform");
        if lower_q.contains("wgsl") || lower_q.contains("contract") || lower_q.contains("binding") {
            expanded_query.push_str(" wgsl_contract");
        }
        if !lower_q.contains("render_shader")
            && !lower_q.contains("rendershader")
            && !lower_q.contains("compute_shader")
            && !lower_q.contains("computeshader")
        {
            expanded_query.push_str(" shaders pixel_shader draw_shader");
            extra_priority.insert("pixel_shader".to_string());
        }
    }
    if lower_q.contains("render_shader")
        || lower_q.contains("rendershader")
        || lower_q.contains("fn vertex")
        || lower_q.contains("fn fragment")
        || lower_q.contains("varyings")
        || lower_q.contains("draw_points")
        || lower_q.contains("draw_lines")
        || lower_q.contains("draw_triangles")
        || lower_q.contains("draw_quads")
        || lower_q.contains("clear_depth")
        || lower_q.contains("clip space")
        || lower_q.contains("clip-space")
        || lower_q.contains("depth buffer")
    {
        expanded_query.push_str(" render_shader draw_triangles draw_quads clear_depth");
        extra_priority.insert("render_shader".to_string());
    }
    if lower_q.contains("compute_shader")
        || lower_q.contains("computeshader")
        || lower_q.contains("fn main(id")
        || lower_q.contains("dispatch")
        || lower_q.contains("storage buffer")
        || lower_q.contains("buffer::")
    {
        expanded_query.push_str(" compute_shader buffer dispatch");
        extra_priority.insert("compute_shader".to_string());
        extra_priority.insert("buffer".to_string());
    }
    if lower_q.contains("texture")
        || lower_q.contains("tex_sample")
        || lower_q.contains("tex_load")
        || lower_q.contains("canvas_to_texture")
        || lower_q.contains("texture_to_canvas")
        || lower_q.contains("write_")
    {
        expanded_query.push_str(" texture canvas_to_texture texture_to_canvas");
        extra_priority.insert("texture".to_string());
    }

    let raw_query_tokens = tokenize_bm25(&expanded_query);
    if raw_query_tokens.is_empty() {
        return Vec::new();
    }

    // Build per-doc term frequencies (title/slug weighted 5x so exact symbol names win).
    let n_docs = COACH_REFERENCE_DOCS.len() as f64;
    let mut doc_tfs: Vec<HashMap<String, usize>> = Vec::with_capacity(COACH_REFERENCE_DOCS.len());
    let mut doc_lens: Vec<usize> = Vec::with_capacity(COACH_REFERENCE_DOCS.len());
    let mut df: HashMap<String, usize> = HashMap::new();

    for doc in COACH_REFERENCE_DOCS {
        let mut tf: HashMap<String, usize> = HashMap::new();
        let mut total_len = 0usize;

        let exact_title = doc.title.trim_end_matches('!').to_ascii_lowercase();
        let exact_slug = doc.slug.to_ascii_lowercase();
        if exact_title.len() >= 2 {
            *tf.entry(exact_title).or_insert(0) += 5;
            total_len += 5;
        }
        if exact_slug.len() >= 2 {
            *tf.entry(exact_slug).or_insert(0) += 5;
            total_len += 5;
        }
        for tok in tokenize_bm25(doc.title)
            .into_iter()
            .chain(tokenize_bm25(doc.slug))
        {
            *tf.entry(tok).or_insert(0) += 1;
            total_len += 1;
        }
        for tok in tokenize_bm25(doc.category)
            .into_iter()
            .chain(tokenize_bm25(doc.arguments))
        {
            *tf.entry(tok).or_insert(0) += 2;
            total_len += 2;
        }
        for tok in tokenize_bm25(doc.description)
            .into_iter()
            .chain(tokenize_bm25(doc.body))
        {
            *tf.entry(tok).or_insert(0) += 1;
            total_len += 1;
        }

        for term in tf.keys() {
            *df.entry(term.clone()).or_insert(0) += 1;
        }
        doc_tfs.push(tf);
        doc_lens.push(total_len.max(1));
    }

    // Cap repeated query terms and expand inflected query words (e.g. `rotating` -> `rotate`)
    // only when the stem exists in the generated reference corpus.
    let mut query_counts: HashMap<String, usize> = HashMap::new();
    let mut query_tokens: Vec<String> = Vec::with_capacity(raw_query_tokens.len());
    let mut push_query_tok = |tok: String| {
        let count = query_counts.entry(tok.clone()).or_insert(0);
        if *count < 2 {
            *count += 1;
            query_tokens.push(tok);
        }
    };
    for tok in raw_query_tokens {
        let missing_in_corpus = !df.contains_key(&tok);
        let stems = if missing_in_corpus {
            light_query_stems(&tok)
        } else {
            Vec::new()
        };
        push_query_tok(tok);
        for stem in stems {
            if df.contains_key(&stem) && !is_stopword(&stem) {
                push_query_tok(stem);
            }
        }
    }

    let avg_dl = doc_lens.iter().sum::<usize>() as f64 / n_docs;
    let k1 = 1.5_f64;
    let b = 0.75_f64;

    let unique_query_set: HashSet<&str> = query_tokens.iter().map(String::as_str).collect();
    let mut scored: Vec<(f64, usize)> = Vec::with_capacity(COACH_REFERENCE_DOCS.len());

    for (idx, doc) in COACH_REFERENCE_DOCS.iter().enumerate() {
        let tf_map = &doc_tfs[idx];
        let dl = doc_lens[idx] as f64;
        let mut score = 0.0_f64;

        for term in &query_tokens {
            let Some(&tf_raw) = tf_map.get(term) else {
                continue;
            };
            let tf = tf_raw as f64;
            let n_qi = *df.get(term).unwrap_or(&0) as f64;
            let idf = ((n_docs - n_qi + 0.5) / (n_qi + 0.5) + 1.0).ln();
            let denom = tf + k1 * (1.0 - b + b * (dl / avg_dl));
            score += idf * (tf * (k1 + 1.0)) / denom;
        }

        // Exact symbol title or slug match boost (e.g. `rect` in query -> `rect.md`).
        let title_clean = doc.title.trim_end_matches('!').to_ascii_lowercase();
        let slug_lower = doc.slug.to_ascii_lowercase();
        if unique_query_set.contains(title_clean.as_str())
            || unique_query_set.contains(slug_lower.as_str())
        {
            score += 6.0;
        }
        // Stronger exact boost when the symbol appears in diagnostics / failing error line.
        if extra_priority.contains(title_clean.as_str())
            || extra_priority.contains(slug_lower.as_str())
        {
            score += 10.0;
        }

        if score > 0.0 {
            scored.push((score, idx));
        }
    }

    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });

    scored
        .into_iter()
        .take(top_k)
        .map(|(_, idx)| &COACH_REFERENCE_DOCS[idx])
        .collect()
}

/// Beginner-friendly instructions shown when the configured model server is unreachable.
pub fn unreachable_server_message(endpoint: &str, detail: &str, engine: CoachEngine) -> String {
    if engine == CoachEngine::BuiltIn {
        return format!("Built-in engine at {endpoint} did not respond ({detail}).");
    }
    if is_loopback_endpoint(endpoint) {
        format!(
            "No local model server reachable at {endpoint} ({detail}).\n\n\
             Start one locally, then click [RETRY]:\n\
             - Ollama:    ollama serve && ollama pull {DEFAULT_COACH_MODEL}\n\
             - LM Studio: Enable Local Server (port 1234), set endpoint http://localhost:1234/v1\n\
             - llama.cpp: llama-server -m <model.gguf> --port 8080, set endpoint http://localhost:8080/v1"
        )
    } else {
        format!(
            "Cannot reach remote model server at {endpoint} ({detail}). Check the URL, that the server is running, and your network connection."
        )
    }
}

/// Mode instruction used instead of the CODE instruction when the CLI Agent `[AGENT]`
/// toggle is on (agent edit mode through Hipparchia's own tools).
pub const AGENT_MODE_INSTRUCTION: &str = "Mode: AGENT EDIT. You can change the sketch, but only through these Hipparchia tools: read_sketch (the sketch open in the editor, with line numbers), list_diagnostics (current compiler and WGSL shader errors), lookup_hipparchia_docs(query) (the API card and reference pages), compile_sketch(candidate_source) (compile a complete candidate sketch with Hipparchia's own compiler) and propose_sketch_edit(new_source, summary) (stage a complete new sketch for the person to review). You have no shell, no file access and no web access. Work like this: read the sketch, look up any Hipparchia function you are not sure about, then call compile_sketch or propose_sketch_edit with the complete new source. If it does not build, read the errors, fix them and call again until it builds, and always finish with propose_sketch_edit on a version that builds. Keep the change as small as possible and keep the person's names, comments, formatting and style. Follow the API card rules (gray values 0..=127, `highlight()` sets the fill to the spot color and a later `fill()` overrides it, WGSL not GLSL). If nothing needs to change, say so and do not propose an edit. You never apply the edit yourself: the person reviews a diff and clicks [APPLY]. End with 1-3 plain sentences saying what you changed and why, without a code block.";

/// Assembles the prompt for an agent edit turn: the same grounded context as CODE mode
/// (sketch, diagnostics, API card, BM25 reference pages, history) with the CODE
/// instruction and example replaced by [`AGENT_MODE_INSTRUCTION`].
pub fn assemble_agent_prompt(ctx: &CoachPromptContext, context_window: usize) -> AssembledPrompt {
    let mut code_ctx = ctx.clone();
    code_ctx.mode = CoachMode::Code;
    let mut prompt = assemble_prompt_with_budget(&code_ctx, context_window);

    let has_errors = ctx.focused_diagnostic.is_some()
        || ctx
            .diagnostics
            .iter()
            .any(|d| d.severity == DiagnosticSeverity::Error);
    let has_question = !ctx.question.trim().is_empty();
    let code_instruction = CoachMode::Code.system_instruction_for(has_errors, has_question);
    let example_block = format!(
        "\n\n{}",
        CoachMode::Code.example_reply_for(has_errors, has_question)
    );

    let mut system = prompt.system_prompt.clone();
    if prompt.example_included {
        system = system.replacen(&example_block, "", 1);
    }
    system = system.replacen(code_instruction, AGENT_MODE_INSTRUCTION, 1);
    prompt.system_prompt = system;
    prompt.example_included = false;
    prompt
}

/// Assembles the grounded system + user prompt for a Coach turn using
/// [`DEFAULT_COACH_CONTEXT_WINDOW`].
///
/// Uses standard OpenAI chat roles (`system` / `user`) with zero model-specific
/// template tokens so the local server applies the active model's chat template.
pub fn assemble_prompt(ctx: &CoachPromptContext) -> AssembledPrompt {
    assemble_prompt_with_budget(ctx, DEFAULT_COACH_CONTEXT_WINDOW)
}

/// Assembles the grounded system + user prompt strictly within a token budget
/// derived from `context_window` minus the mode's reserved output allowance.
///
/// Priority order:
/// 1. System + mode instructions and user question/task footer
/// 2. Compiler/shader diagnostics
/// 3. Sketch source (error region + structural signatures when trimmed)
/// 4. Hipparchia API card (trimmed to relevant identifiers when tight)
/// 5. Retrieved reference pages (fewer / shorter when tight)
pub fn assemble_prompt_with_budget(
    ctx: &CoachPromptContext,
    context_window: usize,
) -> AssembledPrompt {
    let context_window = context_window.max(512);
    let budget = prompt_token_budget(context_window, ctx.mode);
    let sketch_lines: Vec<&str> = ctx.sketch_source.lines().collect();

    let mut retrieval_query = String::new();
    let mut diag_priority_idents: HashSet<String> = HashSet::new();
    if !ctx.question.trim().is_empty() {
        retrieval_query.push_str(ctx.question.trim());
        retrieval_query.push('\n');
    }
    let mut query_diags: Vec<&CompilerDiagnostic> = Vec::new();
    if let Some(diag) = &ctx.focused_diagnostic {
        query_diags.push(diag);
    }
    for diag in ctx.diagnostics.iter().take(4) {
        if !query_diags.contains(&diag) {
            query_diags.push(diag);
        }
    }
    for diag in query_diags {
        append_diagnostic_query_text(diag, &ctx.sketch_source, &mut retrieval_query);
        collect_priority_identifiers(&diag.message, &mut diag_priority_idents);
        if let Some(label) = &diag.label {
            collect_priority_identifiers(label, &mut diag_priority_idents);
        }
        if let Some(src_line) = sketch_lines.get(diag.line_start.saturating_sub(1)) {
            collect_priority_identifiers(src_line, &mut diag_priority_idents);
        }
    }
    if retrieval_query.trim().is_empty() {
        retrieval_query.push_str(&ctx.sketch_source);
    }
    let mut candidate_docs =
        retrieve_reference_docs_with_priority(&retrieval_query, &diag_priority_idents, 3);
    if candidate_docs.is_empty() && !ctx.sketch_source.trim().is_empty() {
        candidate_docs = retrieve_reference_docs(&ctx.sketch_source, 3);
    }

    let has_errors = ctx.focused_diagnostic.is_some()
        || ctx
            .diagnostics
            .iter()
            .any(|d| d.severity == DiagnosticSeverity::Error);
    let trimmed_q = ctx.question.trim();
    let has_question = !trimmed_q.is_empty();

    let mut error_lines: Vec<usize> = Vec::new();
    if let Some(diag) = &ctx.focused_diagnostic {
        if diag.line_start > 0 {
            error_lines.push(diag.line_start);
        }
    }
    for diag in &ctx.diagnostics {
        if diag.severity == DiagnosticSeverity::Error
            && diag.line_start > 0
            && !error_lines.contains(&diag.line_start)
        {
            error_lines.push(diag.line_start);
            if error_lines.len() >= 6 {
                break;
            }
        }
    }
    let primary_error_line = error_lines
        .first()
        .copied()
        .or_else(|| ctx.diagnostics.first().map(|d| d.line_start));

    // Priority 1: System + mode instructions + situational task line
    let sys_core = format!(
        "{COACH_SHARED_INTRO}\n{}",
        ctx.mode.system_instruction_for(has_errors, has_question)
    );
    let mode_example = ctx.mode.example_reply_for(has_errors, has_question);

    let raw_footer = if has_question {
        format!("Question: {trimmed_q}")
    } else if has_errors {
        match error_lines.as_slice() {
            [line] => format!("There is an error on line {line}."),
            [] => "There is an error in the sketch.".to_string(),
            many => {
                let joined = many
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("There are errors on lines {joined}.")
            }
        }
    } else {
        "The sketch compiles and runs with no errors.".to_string()
    };
    let max_footer_tokens = (budget / 4).clamp(48, 384);
    let user_footer = truncate_to_token_budget(&raw_footer, max_footer_tokens);

    let mut remaining = budget
        .saturating_sub(estimate_tokens(&sys_core))
        .saturating_sub(estimate_tokens(&user_footer))
        .saturating_sub(4);

    // Priority 2: Diagnostics or explicit clean-build status
    let mut diagnostics_text = String::new();
    if ctx.focused_diagnostic.is_none() && ctx.diagnostics.is_empty() && remaining > 16 {
        let clean_status =
            "Sketch status: The sketch compiles and runs with no errors or warnings.\n\n";
        let cost = estimate_tokens(clean_status);
        if cost <= remaining {
            diagnostics_text.push_str(clean_status);
            remaining -= cost;
        }
    } else if ctx.focused_diagnostic.is_none() && !has_errors && remaining > 16 {
        let warn_status =
            "Sketch status: The sketch compiles and runs with no errors (only warnings below).\n";
        let cost = estimate_tokens(warn_status);
        if cost <= remaining {
            diagnostics_text.push_str(warn_status);
            remaining -= cost;
        }
    }
    if let Some(diag) = &ctx.focused_diagnostic {
        if remaining > 16 {
            let focused_cap = (remaining / 2).max(96).min(remaining);
            let block = truncate_to_token_budget(
                &format!(
                    "Focused diagnostic:\n{}\n\n",
                    format_diagnostic_for_prompt(diag, &sketch_lines)
                ),
                focused_cap,
            );
            let cost = estimate_tokens(&block);
            if cost <= remaining {
                diagnostics_text.push_str(&block);
                remaining -= cost;
            }
        }
    }
    if !ctx.diagnostics.is_empty() && remaining > 24 {
        let diag_header = "Current compiler/shader diagnostics:\n";
        let mut diag_block = diag_header.to_string();
        let mut added = 0usize;
        let diag_max = ((budget * 35) / 100).max(128).min(remaining);
        for diag in ctx.diagnostics.iter().take(8) {
            let line = format!("- {}\n", format_diagnostic_for_prompt(diag, &sketch_lines));
            let mut next = diag_block.clone();
            next.push_str(&line);
            if estimate_tokens(&format!("{next}\n")) <= diag_max {
                diag_block = next;
                added += 1;
            } else if added == 0 {
                let clipped = truncate_to_token_budget(
                    &line,
                    diag_max
                        .saturating_sub(estimate_tokens(diag_header))
                        .saturating_sub(2)
                        .max(16),
                );
                if !clipped.is_empty() {
                    diag_block.push_str(&clipped);
                    diag_block.push('\n');
                    added += 1;
                }
                break;
            } else {
                break;
            }
        }
        if added > 0 {
            diag_block.push('\n');
            let cost = estimate_tokens(&diag_block);
            if cost <= remaining {
                diagnostics_text.push_str(&diag_block);
                remaining -= cost;
            }
        }
    }

    // Priority 3: Optional mode example — dropped BEFORE trimming/dropping the sketch if tight.
    let full_sketch_est =
        estimate_tokens(&ctx.sketch_source) + sketch_lines.len().saturating_mul(3) + 24;
    let example_block = format!("\n\n{mode_example}");
    let example_cost = estimate_tokens(&example_block);
    let (sys_base, mut example_included) =
        if !mode_example.is_empty() && full_sketch_est + example_cost + 120 <= remaining {
            remaining = remaining.saturating_sub(example_cost);
            (format!("{sys_core}{example_block}"), true)
        } else {
            (sys_core.clone(), false)
        };

    // Priority 4: Sketch (full if fits, else error region + structural signatures)
    let sketch_budget = if full_sketch_est > remaining && remaining > 260 {
        let api_reserve = if remaining > 400 {
            (remaining / 4).min(560)
        } else {
            (remaining / 5).min(320)
        };
        remaining.saturating_sub(api_reserve).max(128)
    } else {
        remaining
    };
    let (sketch_text, sketch_trimmed) =
        format_sketch_within_budget(&sketch_lines, ctx, sketch_budget);
    remaining = remaining.saturating_sub(estimate_tokens(&sketch_text));

    // Priority 4: Recent conversation history (newest kept, oldest dropped first)
    const HISTORY_MSG_OVERHEAD: usize = 6;
    let mut history_messages: Vec<OwnedChatMessage> = Vec::new();
    if !ctx.history.is_empty() && remaining > 40 {
        let api_reserve = if remaining > 500 {
            (remaining / 3).min(480)
        } else if remaining > 300 {
            (remaining / 4).min(240)
        } else {
            0
        };
        let history_budget = remaining
            .saturating_sub(api_reserve)
            .min(((budget * 30) / 100).max(64));
        let mut kept_pairs: Vec<(OwnedChatMessage, OwnedChatMessage)> = Vec::new();
        let mut used_history_tokens = 0usize;

        for turn in ctx.history.iter().rev() {
            let u = turn.user.trim();
            let a_owned = split_thinking_output(&turn.assistant, false).answer;
            let a = a_owned.trim();
            if u.is_empty() && a.is_empty() {
                continue;
            }
            let pair_cost = estimate_tokens(u) + estimate_tokens(a) + HISTORY_MSG_OVERHEAD * 2;
            if used_history_tokens + pair_cost <= history_budget {
                kept_pairs.push((
                    OwnedChatMessage {
                        role: "user".to_string(),
                        content: u.to_string(),
                    },
                    OwnedChatMessage {
                        role: "assistant".to_string(),
                        content: a.to_string(),
                    },
                ));
                used_history_tokens += pair_cost;
            } else if kept_pairs.is_empty() && history_budget >= HISTORY_MSG_OVERHEAD * 2 + 24 {
                let inner_budget = history_budget - HISTORY_MSG_OVERHEAD * 2;
                let user_cap = ((inner_budget * 35) / 100).max(12);
                let asst_cap = inner_budget.saturating_sub(user_cap).max(12);
                let u_clip = truncate_to_token_budget(u, user_cap);
                let a_clip = truncate_to_token_budget(a, asst_cap);
                let clipped_cost =
                    estimate_tokens(&u_clip) + estimate_tokens(&a_clip) + HISTORY_MSG_OVERHEAD * 2;
                if clipped_cost <= history_budget && (!u_clip.is_empty() || !a_clip.is_empty()) {
                    kept_pairs.push((
                        OwnedChatMessage {
                            role: "user".to_string(),
                            content: u_clip,
                        },
                        OwnedChatMessage {
                            role: "assistant".to_string(),
                            content: a_clip,
                        },
                    ));
                    used_history_tokens += clipped_cost;
                }
                break;
            } else {
                break;
            }
        }

        kept_pairs.reverse();
        for (u_msg, a_msg) in kept_pairs {
            history_messages.push(u_msg);
            history_messages.push(a_msg);
        }
        remaining = remaining.saturating_sub(used_history_tokens);
    }

    // Priority 5: API card (full if fits, else trimmed to identifiers in sketch/diagnostics/question/history)
    // Reserve a minimum slice for at least one retrieved reference page when candidate docs exist
    // so the full API card never crowds out all reference docs (especially in CODE mode at 4K).
    let docs_heading = "\n\nRelevant Hipparchia Reference pages:";
    let heading_cost = estimate_tokens(docs_heading);
    let min_doc_reserve = if !candidate_docs.is_empty() && remaining > heading_cost + 160 {
        let first_doc_cost = estimate_tokens(&format_ref_doc_full(candidate_docs[0]));
        let desired = heading_cost + first_doc_cost.clamp(80, 180);
        desired.min(remaining / 4)
    } else {
        0
    };
    let api_card_budget = remaining.saturating_sub(min_doc_reserve);

    let mut api_card_text = String::new();
    let mut api_card_trimmed = false;
    let full_card_cost = estimate_tokens(&format!("\n\n{COACH_API_CARD}"));
    if full_card_cost <= api_card_budget {
        api_card_text = COACH_API_CARD.to_string();
        remaining -= full_card_cost;
    } else if api_card_budget > 24 {
        let mut idents = HashSet::new();
        collect_identifiers(&ctx.sketch_source, &mut idents);
        collect_identifiers(&ctx.question, &mut idents);
        for msg in &history_messages {
            collect_identifiers(&msg.content, &mut idents);
        }
        if let Some(diag) = &ctx.focused_diagnostic {
            collect_identifiers(
                &format_diagnostic_for_prompt(diag, &sketch_lines),
                &mut idents,
            );
        }
        for diag in ctx.diagnostics.iter().take(8) {
            collect_identifiers(
                &format_diagnostic_for_prompt(diag, &sketch_lines),
                &mut idents,
            );
        }
        let trimmed_card = build_trimmed_api_card(&idents, api_card_budget.saturating_sub(2));
        if !trimmed_card.is_empty() {
            let cost = estimate_tokens(&format!("\n\n{trimmed_card}"));
            if cost <= remaining {
                api_card_text = trimmed_card;
                api_card_trimmed = true;
                remaining -= cost;
            }
        }
    } else {
        api_card_trimmed = true;
    }

    // Priority 6: Retrieved reference pages (fewer / shorter when tight)
    let mut retrieved_docs: Vec<&'static CoachRefDoc> = Vec::new();
    let mut doc_blocks: Vec<String> = Vec::new();
    if !candidate_docs.is_empty() && remaining > heading_cost + 24 {
        let mut docs_remaining = remaining - heading_cost;
        for doc in candidate_docs {
            if docs_remaining < 28 {
                break;
            }
            let full_doc = format_ref_doc_full(doc);
            let full_cost = estimate_tokens(&full_doc);
            if full_cost <= docs_remaining {
                doc_blocks.push(full_doc);
                retrieved_docs.push(doc);
                docs_remaining -= full_cost;
            } else {
                let compact_doc = format_ref_doc_compact(doc, docs_remaining);
                let compact_cost = estimate_tokens(&compact_doc);
                if !compact_doc.is_empty() && compact_cost <= docs_remaining {
                    doc_blocks.push(compact_doc);
                    retrieved_docs.push(doc);
                }
                break;
            }
        }
    }

    let mut system_prompt = sys_base.clone();
    if !api_card_text.is_empty() {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(&api_card_text);
    }
    if !doc_blocks.is_empty() {
        system_prompt.push_str("\n\nRelevant Hipparchia Reference pages:\n");
        for block in &doc_blocks {
            system_prompt.push_str(block);
            system_prompt.push('\n');
        }
    }

    let mut user_prompt = format!("{diagnostics_text}{sketch_text}{user_footer}");

    let count_history_tokens = |msgs: &[OwnedChatMessage]| -> usize {
        msgs.iter()
            .map(|m| estimate_tokens(&m.content) + HISTORY_MSG_OVERHEAD)
            .sum()
    };

    // Final hard guard: never exceed `budget` (drop oldest history pairs first).
    while history_messages.len() >= 2
        && estimate_tokens(&system_prompt)
            + count_history_tokens(&history_messages)
            + estimate_tokens(&user_prompt)
            > budget
    {
        history_messages.drain(0..2);
    }

    let hist_tokens = count_history_tokens(&history_messages);
    let total_tokens =
        estimate_tokens(&system_prompt) + hist_tokens + estimate_tokens(&user_prompt);
    if total_tokens > budget {
        let excess = total_tokens - budget;
        let sys_tok = estimate_tokens(&system_prompt);
        let sys_base_tok = estimate_tokens(&sys_base);
        if sys_tok.saturating_sub(excess) >= sys_base_tok {
            system_prompt = truncate_to_token_budget(&system_prompt, sys_tok - excess);
        } else {
            system_prompt = sys_core;
            example_included = false;
            let user_allowed = budget
                .saturating_sub(estimate_tokens(&system_prompt))
                .saturating_sub(hist_tokens)
                .max(32);
            user_prompt = truncate_to_token_budget(&user_prompt, user_allowed);
        }
    }

    let estimated_tokens = estimate_tokens(&system_prompt)
        + count_history_tokens(&history_messages)
        + estimate_tokens(&user_prompt);
    AssembledPrompt {
        mode: ctx.mode,
        system_prompt,
        user_prompt,
        history_messages,
        retrieved_docs,
        context_window,
        prompt_budget: budget,
        estimated_tokens,
        sketch_trimmed,
        api_card_trimmed,
        example_included,
        original_sketch: ctx.sketch_source.clone(),
        primary_error_line,
    }
}

fn collect_identifiers(text: &str, out: &mut HashSet<String>) {
    let flush = |word: &mut String, out: &mut HashSet<String>| {
        if word.is_empty() {
            return;
        }
        let lower = word.to_ascii_lowercase();
        if lower.len() >= 2 {
            out.insert(lower);
        }
        let camel_parts = split_camel_case(word);
        if camel_parts.len() > 1 {
            let snake = camel_parts
                .iter()
                .map(|p| p.to_ascii_lowercase())
                .collect::<Vec<_>>()
                .join("_");
            if snake.len() >= 2 {
                out.insert(snake);
            }
            for part in camel_parts {
                let p = part.to_ascii_lowercase();
                if p.len() >= 2 && !is_stopword(&p) {
                    out.insert(p);
                }
            }
        }
        word.clear();
    };

    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if cur.is_empty() && ch.is_ascii_digit() {
                continue;
            }
            cur.push(ch);
        } else {
            flush(&mut cur, out);
        }
    }
    flush(&mut cur, out);
}

fn collect_priority_identifiers(text: &str, out: &mut HashSet<String>) {
    let flush = |word: &mut String, out: &mut HashSet<String>| {
        if word.is_empty() {
            return;
        }
        let lower = word.to_ascii_lowercase();
        if lower.len() >= 2 && !is_stopword(&lower) {
            out.insert(lower);
        }
        let camel_parts = split_camel_case(word);
        if camel_parts.len() > 1 {
            let snake = camel_parts
                .iter()
                .map(|p| p.to_ascii_lowercase())
                .collect::<Vec<_>>()
                .join("_");
            if snake.len() >= 2 && !is_stopword(&snake) {
                out.insert(snake);
            }
        }
        word.clear();
    };

    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if cur.is_empty() && ch.is_ascii_digit() {
                continue;
            }
            cur.push(ch);
        } else {
            flush(&mut cur, out);
        }
    }
    flush(&mut cur, out);
}

fn is_signature_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() || t.starts_with("//") {
        return false;
    }
    t.starts_with("use ")
        || t.starts_with("#[derive")
        || t.starts_with("struct ")
        || t.starts_with("pub struct ")
        || t.starts_with("enum ")
        || t.starts_with("pub enum ")
        || t.starts_with("type ")
        || t.starts_with("pub type ")
        || t.starts_with("const ")
        || t.starts_with("pub const ")
        || t.starts_with("static ")
        || t.starts_with("impl ")
        || t.starts_with("fn ")
        || t.starts_with("pub fn ")
        || t.starts_with("sketch!(")
}

fn render_numbered_lines(
    lines: &[&str],
    kept: &std::collections::BTreeSet<usize>,
    num_width: usize,
    header: &str,
) -> String {
    let pad_gap = " ".repeat(num_width);
    let mut out = format!("{header}\n```rust\n");
    let mut prev: Option<usize> = None;
    for &idx in kept {
        match prev {
            Some(p) if idx > p + 1 => {
                if idx == p + 2 {
                    let mid = p + 1;
                    out.push_str(&format!("{:>num_width$} | {}\n", mid + 1, lines[mid]));
                } else {
                    out.push_str(&format!(
                        "{pad_gap} | // ... (lines {}-{idx} omitted)\n",
                        p + 2
                    ));
                }
            }
            None if idx > 0 => {
                out.push_str(&format!("{pad_gap} | // ... (lines 1-{idx} omitted)\n"));
            }
            _ => {}
        }
        out.push_str(&format!("{:>num_width$} | {}\n", idx + 1, lines[idx]));
        prev = Some(idx);
    }
    if let Some(p) = prev {
        if p + 1 < lines.len() {
            out.push_str(&format!(
                "{pad_gap} | // ... (lines {}-{} omitted)\n",
                p + 2,
                lines.len()
            ));
        }
    }
    out.push_str("```\n\n");
    out
}

fn format_sketch_within_budget(
    sketch_lines: &[&str],
    ctx: &CoachPromptContext,
    budget_tokens: usize,
) -> (String, bool) {
    let num_width = sketch_lines.len().to_string().len().max(3);
    let mut full = String::from("Current sketch (with 1-based line numbers):\n```rust\n");
    for (idx, line) in sketch_lines.iter().enumerate() {
        full.push_str(&format!("{:>num_width$} | {line}\n", idx + 1));
    }
    full.push_str("```\n\n");
    if estimate_tokens(&full) <= budget_tokens {
        return (full, false);
    }

    let trimmed_header =
        "Current sketch (trimmed to fit context; showing error region and signatures, 1-based line numbers):";
    if budget_tokens <= 24 || sketch_lines.is_empty() {
        return (truncate_to_token_budget(&full, budget_tokens), true);
    }

    let mut anchors: Vec<usize> = Vec::new();
    let mut push_anchor = |line1: usize| {
        if line1 >= 1 && line1 <= sketch_lines.len() {
            let idx = line1 - 1;
            if !anchors.contains(&idx) {
                anchors.push(idx);
            }
        }
    };
    if let Some(diag) = &ctx.focused_diagnostic {
        push_anchor(diag.line_start);
    }
    for diag in ctx.diagnostics.iter().take(8) {
        push_anchor(diag.line_start);
    }
    if anchors.is_empty() {
        let mut q_idents = HashSet::new();
        collect_identifiers(&ctx.question, &mut q_idents);
        for (i, line) in sketch_lines.iter().enumerate() {
            let lower = line.to_ascii_lowercase();
            if lower.contains("fn draw")
                || lower.contains("fn setup")
                || q_idents
                    .iter()
                    .any(|id| id.len() >= 3 && lower.contains(id))
            {
                anchors.push(i);
            }
            if anchors.len() >= 6 {
                break;
            }
        }
        if anchors.is_empty() {
            anchors.push(0);
        }
    }

    let mut kept = std::collections::BTreeSet::new();
    let try_add = |idx: usize, kept: &mut std::collections::BTreeSet<usize>| -> bool {
        if idx >= sketch_lines.len() {
            return false;
        }
        if kept.contains(&idx) {
            return true;
        }
        kept.insert(idx);
        let candidate = render_numbered_lines(sketch_lines, kept, num_width, trimmed_header);
        if estimate_tokens(&candidate) <= budget_tokens {
            true
        } else {
            kept.remove(&idx);
            false
        }
    };

    for &a in &anchors {
        try_add(a, &mut kept);
    }
    for &a in anchors.iter().take(3) {
        for delta in 1..=2 {
            if let Some(prev) = a.checked_sub(delta) {
                try_add(prev, &mut kept);
            }
            try_add(a + delta, &mut kept);
        }
    }

    for (i, line) in sketch_lines.iter().enumerate() {
        if is_signature_line(line) {
            try_add(i, &mut kept);
        }
    }

    let max_radius = sketch_lines.len().max(1);
    for r in 1..=max_radius {
        let mut added_any = false;
        for &a in &anchors {
            if let Some(prev) = a.checked_sub(r) {
                if !kept.contains(&prev) && try_add(prev, &mut kept) {
                    added_any = true;
                }
            }
            let next = a + r;
            if next < sketch_lines.len() && !kept.contains(&next) && try_add(next, &mut kept) {
                added_any = true;
            }
        }
        if !added_any {
            let any_in_range = anchors
                .iter()
                .any(|&a| a >= r || a + r < sketch_lines.len());
            if !any_in_range || r > 8 {
                break;
            }
        }
    }

    if kept.is_empty() {
        let anchor_idx = anchors.first().copied().unwrap_or(0);
        let single_line = format!(
            "{:>num_width$} | {}",
            anchor_idx + 1,
            sketch_lines.get(anchor_idx).copied().unwrap_or("")
        );
        let wrapper = format!("{trimmed_header}\n```rust\n");
        let closer = "\n```\n\n";
        let line_budget = budget_tokens
            .saturating_sub(estimate_tokens(&wrapper))
            .saturating_sub(estimate_tokens(closer))
            .max(8);
        return (
            format!(
                "{wrapper}{}{closer}",
                truncate_to_token_budget(&single_line, line_budget)
            ),
            true,
        );
    }

    let rendered = render_numbered_lines(sketch_lines, &kept, num_width, trimmed_header);
    if estimate_tokens(&rendered) <= budget_tokens {
        (rendered, true)
    } else {
        (truncate_to_token_budget(&rendered, budget_tokens), true)
    }
}

fn is_core_prelude_symbol(sym: &str) -> bool {
    matches!(
        sym,
        "size"
            | "background"
            | "fill"
            | "stroke"
            | "no_fill"
            | "no_stroke"
            | "rect"
            | "circle"
            | "sketch"
    )
}

fn is_shader_hint_ident(sym: &str) -> bool {
    matches!(
        sym,
        "pixelshader"
            | "pixel_shader"
            | "rendershader"
            | "render_shader"
            | "computeshader"
            | "compute_shader"
            | "draw_shader"
            | "draw_points"
            | "draw_points_instanced"
            | "draw_lines"
            | "draw_lines_instanced"
            | "draw_triangles"
            | "draw_triangles_instanced"
            | "draw_quads"
            | "draw_quads_instanced"
            | "dispatch"
            | "dispatch_2d"
            | "dispatch_3d"
            | "buffer"
            | "buffer_read"
            | "set_buffer"
            | "texture"
            | "texture_read"
            | "set_texture"
            | "canvas_to_texture"
            | "canvas_to_texture_new"
            | "texture_to_canvas"
            | "clear_depth"
            | "shade"
            | "vertex"
            | "fragment"
            | "varyings"
            | "wgsl"
            | "uniform"
            | "uniformvalue"
            | "vec2f"
            | "vec3f"
            | "vec4f"
            | "vec2u"
            | "vec3u"
            | "vec4u"
            | "mat2x2f"
            | "mat3x3f"
            | "mat4x4f"
            | "float"
            | "float2"
            | "float3"
            | "float4"
            | "matrix2"
            | "matrix3"
            | "matrix4"
            | "tex_sample"
            | "tex_load"
            | "tex_gray"
            | "tex_is_highlight"
            | "tex_alpha"
            | "tex_size"
            | "tex_pixel"
            | "canvas"
            | "shader"
            | "shaders"
    )
}

fn extract_entry_identifiers(entry: &str) -> Vec<String> {
    let mut set = HashSet::new();
    collect_identifiers(entry, &mut set);
    set.into_iter()
        .filter(|lower| {
            !matches!(
                lower.as_str(),
                "fn" | "const"
                    | "type"
                    | "mut"
                    | "self"
                    | "impl"
                    | "f32"
                    | "u8"
                    | "u16"
                    | "u32"
                    | "u64"
                    | "i32"
                    | "bool"
                    | "usize"
                    | "str"
                    | "wgsl"
            )
        })
        .collect()
}

fn build_trimmed_api_card(relevant_idents: &HashSet<String>, budget_tokens: usize) -> String {
    if budget_tokens <= 20 {
        return String::new();
    }
    let lines: Vec<&str> = COACH_API_CARD.lines().collect();
    let mut header_lines: Vec<String> = Vec::new();
    let mut idx = 0usize;
    while idx < lines.len() && !lines[idx].trim().is_empty() {
        header_lines.push(lines[idx].to_string());
        idx += 1;
    }
    if let Some(first) = header_lines.first_mut() {
        *first = "Hipparchia API Card (trimmed to relevant APIs):".to_string();
    }

    let mentions_shader = relevant_idents.iter().any(|id| is_shader_hint_ident(id));

    let mut out_lines: Vec<String> = Vec::new();
    let mut used_tokens = 0usize;
    let try_push = |line: String, out: &mut Vec<String>, used: &mut usize| -> bool {
        let cost = if out.is_empty() {
            estimate_tokens(&line)
        } else {
            estimate_tokens(&format!("\n{line}"))
        };
        if *used + cost > budget_tokens {
            return false;
        }
        out.push(line);
        *used += cost;
        true
    };

    for hl in header_lines {
        if !try_push(hl.clone(), &mut out_lines, &mut used_tokens) {
            return if out_lines.is_empty() {
                truncate_to_token_budget(&hl, budget_tokens)
            } else {
                out_lines.join("\n")
            };
        }
    }

    let mut matched_sections: Vec<(String, Vec<String>)> = Vec::new();
    let mut fallback_prelude: Vec<String> = Vec::new();
    let mut current_section = String::new();
    let mut current_entries: Vec<String> = Vec::new();

    for &line in &lines[idx..] {
        if line.trim().is_empty() {
            continue;
        }
        if !line.starts_with("- ") {
            if !current_section.is_empty() && !current_entries.is_empty() {
                matched_sections.push((
                    std::mem::take(&mut current_section),
                    std::mem::take(&mut current_entries),
                ));
            }
            current_section = line.to_string();
            current_entries.clear();
            continue;
        }

        let is_wgsl_section = current_section.starts_with("WGSL ");
        if is_wgsl_section && !mentions_shader {
            continue;
        }

        if line.contains("; ") {
            if let Some(colon_idx) = line.find(": ") {
                let prefix = &line[..colon_idx + 2];
                let owner_part = line[2..colon_idx].trim().to_ascii_lowercase();
                let kept_items: Vec<&str> = line[colon_idx + 2..]
                    .split("; ")
                    .filter(|item| {
                        let primary: String = item
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                            .collect::<String>()
                            .to_ascii_lowercase();
                        primary.len() >= 2 && relevant_idents.contains(&primary)
                    })
                    .collect();
                if !kept_items.is_empty() {
                    current_entries.push(format!("{prefix}{}", kept_items.join("; ")));
                } else if !is_wgsl_section && relevant_idents.contains(&owner_part) {
                    current_entries.push(line.to_string());
                }
                continue;
            }
        }

        if is_wgsl_section {
            current_entries.push(line.to_string());
            continue;
        }

        let idents = extract_entry_identifiers(line);
        if idents.iter().any(|id| relevant_idents.contains(id)) {
            current_entries.push(line.to_string());
        } else if current_section.starts_with("Rust prelude")
            && idents.iter().any(|id| is_core_prelude_symbol(id))
        {
            fallback_prelude.push(line.to_string());
        }
    }
    if !current_section.is_empty() && !current_entries.is_empty() {
        matched_sections.push((current_section, current_entries));
    }

    let already_has_prelude = matched_sections
        .iter()
        .any(|(title, _)| title.starts_with("Rust prelude"));

    for (title, entries) in matched_sections {
        if !try_push(String::new(), &mut out_lines, &mut used_tokens)
            || !try_push(title, &mut out_lines, &mut used_tokens)
        {
            break;
        }
        for entry in entries {
            if !try_push(entry, &mut out_lines, &mut used_tokens) {
                break;
            }
        }
    }

    if !fallback_prelude.is_empty() && used_tokens + 32 < budget_tokens {
        let can_add = if already_has_prelude {
            true
        } else {
            try_push(String::new(), &mut out_lines, &mut used_tokens)
                && try_push(
                    "Rust prelude (core):".to_string(),
                    &mut out_lines,
                    &mut used_tokens,
                )
        };
        if can_add {
            for entry in fallback_prelude {
                if !try_push(entry, &mut out_lines, &mut used_tokens) {
                    break;
                }
            }
        }
    }

    out_lines.join("\n")
}

fn close_unclosed_fence(text: &str) -> String {
    let mut in_fence = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
        }
    }
    if in_fence {
        format!("{text}\n```")
    } else {
        text.to_string()
    }
}

fn format_ref_doc_full(doc: &CoachRefDoc) -> String {
    let mut s = format!(
        "\n### {} [{}] ({})\n{}",
        doc.title, doc.category, doc.url, doc.description
    );
    if !doc.arguments.is_empty() {
        s.push_str(&format!("\nArguments: {}", doc.arguments));
    }
    if !doc.body.is_empty() {
        s.push('\n');
        s.push_str(&close_unclosed_fence(doc.body));
    }
    s
}

fn format_ref_doc_compact(doc: &CoachRefDoc, max_tokens: usize) -> String {
    let header = format!(
        "\n### {} [{}] ({})\n{}",
        doc.title, doc.category, doc.url, doc.description
    );
    let with_args = if doc.arguments.is_empty() {
        header.clone()
    } else {
        format!("{header}\nArguments: {}", doc.arguments)
    };
    if estimate_tokens(&with_args) <= max_tokens {
        if !doc.body.is_empty() {
            let body_budget = max_tokens
                .saturating_sub(estimate_tokens(&with_args))
                .saturating_sub(8);
            if body_budget >= 24 {
                let excerpt =
                    close_unclosed_fence(&truncate_to_token_budget(doc.body, body_budget));
                let combined = format!("{with_args}\n{excerpt}");
                if !excerpt.is_empty() && estimate_tokens(&combined) <= max_tokens {
                    return combined;
                }
            }
        }
        return with_args;
    }
    if estimate_tokens(&header) <= max_tokens {
        return header;
    }
    truncate_to_token_budget(&header, max_tokens)
}

fn append_diagnostic_query_text(diag: &CompilerDiagnostic, sketch_source: &str, out: &mut String) {
    if let Some(code) = &diag.code {
        out.push_str(code);
        out.push(' ');
    }
    out.push_str(&diag.message);
    out.push(' ');
    if let Some(label) = &diag.label {
        out.push_str(label);
        out.push(' ');
    }
    if let Some(src_line) = sketch_source.lines().nth(diag.line_start.saturating_sub(1)) {
        out.push_str(src_line);
        out.push(' ');
    }
    out.push('\n');
}

fn format_diagnostic_for_prompt(diag: &CompilerDiagnostic, sketch_lines: &[&str]) -> String {
    let mut s = format!(
        "[{}] line {}:{} {}",
        diag.severity.label().to_uppercase(),
        diag.line_start,
        diag.column_start,
        diag.display_headline()
    );
    if let Some(label) = &diag.label {
        if !label.is_empty() && label != &diag.message {
            s.push_str(" -- ");
            s.push_str(label);
        }
    }
    for note in diag.notes.iter().take(2) {
        s.push_str(" | ");
        s.push_str(note);
    }
    if let Some(src_line) = sketch_lines.get(diag.line_start.saturating_sub(1)) {
        let trimmed = src_line.trim();
        if !trimmed.is_empty() {
            s.push_str(&format!(" (code: `{trimmed}`)"));
        }
    }
    s
}

/// Extracts fenced code blocks from a Markdown response, prioritizing `rust`/`rs` blocks first.
pub fn extract_rust_code_blocks(markdown: &str) -> Vec<String> {
    let normalized = normalize_inline_fences(markdown);
    let mut rust_blocks = Vec::new();
    let mut generic_blocks = Vec::new();
    let mut lines = normalized.lines().peekable();

    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if let Some(lang_raw) = trimmed.strip_prefix("```") {
            let lang = lang_raw
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let mut body = Vec::new();
            for inner in lines.by_ref() {
                if inner.trim().starts_with("```") {
                    break;
                }
                body.push(inner);
            }
            let code = body.join("\n").trim().to_string();
            if code.is_empty() {
                continue;
            }
            if lang == "rust" || lang == "rs" {
                rust_blocks.push(code);
            } else if lang.is_empty() {
                generic_blocks.push(code);
            }
        }
    }

    rust_blocks.extend(generic_blocks);
    rust_blocks
}

/// Strips optional ` 12 | ` line-number prefixes in case a small model echoes them back.
pub fn strip_line_number_prefixes(code: &str) -> String {
    let non_empty: Vec<&str> = code.lines().filter(|l| !l.trim().is_empty()).collect();
    if non_empty.is_empty() {
        return code.to_string();
    }
    let numbered_count = non_empty
        .iter()
        .filter(|l| split_line_number_prefix(l).is_some())
        .count();
    if numbered_count * 2 < non_empty.len() {
        return code.to_string();
    }
    code.lines()
        .map(|l| split_line_number_prefix(l).unwrap_or(l))
        .collect::<Vec<_>>()
        .join("\n")
}

fn split_line_number_prefix(line: &str) -> Option<&str> {
    let trimmed_start = line.trim_start();
    let pipe_idx = trimmed_start.find('|')?;
    let digits = trimmed_start[..pipe_idx].trim();
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let after = &trimmed_start[pipe_idx + 1..];
    Some(after.strip_prefix(' ').unwrap_or(after))
}

/// Context used to splice targeted `REPLACE` / function / error-line CODE fixes
/// back into the active sketch before running the compile gate.
#[derive(Debug, Clone)]
pub struct CodeSpliceContext<'a> {
    pub original_source: &'a str,
    pub error_line: Option<usize>,
}

struct ReplacePatch {
    start_line: usize,
    end_line: usize,
    code: String,
}

fn leading_spaces(line: &str) -> &str {
    let len = line
        .bytes()
        .take_while(|b| *b == b' ' || *b == b'\t')
        .count();
    &line[..len]
}

fn reindent_block_to_match(code: &str, target_indent: &str) -> String {
    let lines: Vec<&str> = code.split('\n').collect();
    let Some(min_indent) = lines
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| leading_spaces(l).len())
        .min()
    else {
        return code.to_string();
    };
    lines
        .into_iter()
        .map(|l| {
            if l.trim().is_empty() {
                l.to_string()
            } else {
                format!("{target_indent}{}", &l[min_indent..])
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn extract_replace_patches(markdown: &str) -> Vec<ReplacePatch> {
    let normalized = normalize_inline_fences(markdown);
    let mut patches = Vec::new();
    let lines: Vec<&str> = normalized.lines().collect();
    let mut i = 0usize;
    let mut pending_range: Option<(usize, usize)> = None;

    while i < lines.len() {
        let trimmed = lines[i].trim();
        if let Some(range) = parse_replace_directive(trimmed) {
            pending_range = Some(range);
            i += 1;
            continue;
        }
        if let Some(lang_raw) = trimmed.strip_prefix("```") {
            let lang = lang_raw
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            i += 1;
            let mut body = Vec::new();
            while i < lines.len() && !lines[i].trim().starts_with("```") {
                body.push(lines[i]);
                i += 1;
            }
            if i < lines.len() {
                i += 1;
            }
            if let Some((start_line, end_line)) = pending_range {
                if lang == "rust" || lang == "rs" || lang.is_empty() {
                    let cleaned = strip_line_number_prefixes(&body.join("\n"));
                    if !cleaned.trim().is_empty() {
                        patches.push(ReplacePatch {
                            start_line,
                            end_line,
                            code: cleaned,
                        });
                    }
                }
            }
            pending_range = None;
            continue;
        }
        if !trimmed.is_empty() {
            pending_range = None;
        }
        i += 1;
    }
    patches
}

fn normalize_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn split_top_level_statements(line: &str) -> Vec<&str> {
    let mut stmts = Vec::new();
    let mut start = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut paren_depth = 0usize;
    let mut brace_depth = 0usize;
    let mut bracket_depth = 0usize;

    for (idx, ch) in line.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '(' => paren_depth += 1,
            ')' => paren_depth = paren_depth.saturating_sub(1),
            '{' => brace_depth += 1,
            '}' => brace_depth = brace_depth.saturating_sub(1),
            '[' => bracket_depth += 1,
            ']' => bracket_depth = bracket_depth.saturating_sub(1),
            ';' if paren_depth == 0 && brace_depth == 0 && bracket_depth == 0 => {
                let end = idx + ch.len_utf8();
                let part = line[start..end].trim();
                if !part.is_empty() {
                    stmts.push(part);
                }
                start = end;
            }
            _ => {}
        }
    }
    let tail = line[start..].trim();
    if !tail.is_empty() {
        stmts.push(tail);
    }
    stmts
}

/// Drops leading or trailing lines/statements in a spliced snippet that
/// duplicate the immediately adjacent unchanged lines in `orig_lines`
/// (comparing with normalized whitespace).
fn dedupe_adjacent_splice_snippet<S: AsRef<str>>(
    snippet: &str,
    orig_lines: &[S],
    start_idx: usize,
    end_idx: usize,
) -> String {
    let trimmed_snippet = snippet.strip_suffix('\n').unwrap_or(snippet);
    let mut lines: Vec<String> = trimmed_snippet.split('\n').map(str::to_string).collect();
    if lines.is_empty() {
        return snippet.to_string();
    }

    let mut prev_non_empty: Vec<String> = Vec::new();
    for line in orig_lines[..start_idx].iter().rev() {
        let norm = normalize_whitespace(line.as_ref());
        if !norm.is_empty() {
            prev_non_empty.push(norm);
            if prev_non_empty.len() >= 4 {
                break;
            }
        }
    }
    prev_non_empty.reverse();

    let mut next_non_empty: Vec<String> = Vec::new();
    if end_idx + 1 < orig_lines.len() {
        for line in &orig_lines[end_idx + 1..] {
            let norm = normalize_whitespace(line.as_ref());
            if !norm.is_empty() {
                next_non_empty.push(norm);
                if next_non_empty.len() >= 4 {
                    break;
                }
            }
        }
    }

    // 1. Drop leading whole lines matching preceding unchanged lines.
    if !prev_non_empty.is_empty() && lines.len() > 1 {
        let max_k = prev_non_empty.len().min(lines.len() - 1);
        let mut drop_lead = 0usize;
        for k in (1..=max_k).rev() {
            let matches = (0..k).all(|j| {
                normalize_whitespace(&lines[j]) == prev_non_empty[prev_non_empty.len() - k + j]
            });
            if matches {
                drop_lead = k;
                break;
            }
        }
        if drop_lead > 0 {
            lines.drain(0..drop_lead);
        }
    }

    // 2. Drop leading statements on the first line matching preceding unchanged line(s).
    if !prev_non_empty.is_empty() && !lines.is_empty() {
        let first_line = lines[0].clone();
        let stmts = split_top_level_statements(&first_line);
        if stmts.len() > 1 {
            let reserve = usize::from(lines.len() == 1);
            let max_k = prev_non_empty
                .len()
                .min(stmts.len().saturating_sub(reserve));
            let mut drop_stmts = 0usize;
            for k in (1..=max_k).rev() {
                let matches = (0..k).all(|j| {
                    normalize_whitespace(stmts[j]) == prev_non_empty[prev_non_empty.len() - k + j]
                });
                if matches {
                    drop_stmts = k;
                    break;
                }
            }
            if drop_stmts > 0 {
                let rest = stmts[drop_stmts..].join(" ");
                if !rest.is_empty() {
                    lines[0] = rest;
                } else if lines.len() > 1 {
                    lines.remove(0);
                }
            }
        }
    }

    // 3. Drop trailing whole lines matching following unchanged lines.
    if !next_non_empty.is_empty() && lines.len() > 1 {
        let max_k = next_non_empty.len().min(lines.len() - 1);
        let mut drop_trail = 0usize;
        for k in (1..=max_k).rev() {
            let start = lines.len() - k;
            let matches =
                (0..k).all(|j| normalize_whitespace(&lines[start + j]) == next_non_empty[j]);
            if matches {
                drop_trail = k;
                break;
            }
        }
        if drop_trail > 0 {
            lines.truncate(lines.len() - drop_trail);
        }
    }

    // 4. Drop trailing statements on the last line matching following unchanged line(s).
    if !next_non_empty.is_empty() && !lines.is_empty() {
        let last_idx = lines.len() - 1;
        let last_line = lines[last_idx].clone();
        let stmts = split_top_level_statements(&last_line);
        if stmts.len() > 1 {
            let reserve = usize::from(lines.len() == 1);
            let max_k = next_non_empty
                .len()
                .min(stmts.len().saturating_sub(reserve));
            let mut drop_stmts = 0usize;
            for k in (1..=max_k).rev() {
                let start = stmts.len() - k;
                let matches =
                    (0..k).all(|j| normalize_whitespace(stmts[start + j]) == next_non_empty[j]);
                if matches {
                    drop_stmts = k;
                    break;
                }
            }
            if drop_stmts > 0 {
                let kept = stmts[..stmts.len() - drop_stmts].join(" ");
                if !kept.is_empty() {
                    lines[last_idx] = kept;
                } else if lines.len() > 1 {
                    lines.pop();
                }
            }
        }
    }

    let out = lines.join("\n");
    if out.trim().is_empty() {
        snippet.to_string()
    } else {
        out
    }
}

fn apply_replace_patches(original_source: &str, patches: &[ReplacePatch]) -> Option<String> {
    if patches.is_empty() {
        return None;
    }
    let orig_lines = split_lines_for_diff(original_source);
    if orig_lines.is_empty() {
        return None;
    }
    let mut indices: Vec<usize> = (0..patches.len()).collect();
    indices.sort_by(|&a, &b| patches[b].start_line.cmp(&patches[a].start_line));

    let mut next_lines: Vec<String> = orig_lines.iter().map(|s| (*s).to_string()).collect();
    let mut prev_start = usize::MAX;
    for idx in indices {
        let p = &patches[idx];
        if p.code.contains("sketch!(") && (p.end_line - p.start_line) < orig_lines.len() / 2 {
            return None;
        }
        if p.start_line < 1 || p.end_line > next_lines.len() || p.end_line >= prev_start {
            return None;
        }
        let target_indent = leading_spaces(&next_lines[p.start_line - 1]).to_string();
        let trimmed_code = p.code.strip_suffix('\n').unwrap_or(&p.code);
        let deduped = dedupe_adjacent_splice_snippet(
            trimmed_code,
            &next_lines,
            p.start_line - 1,
            p.end_line - 1,
        );
        let indented = reindent_block_to_match(&deduped, &target_indent);
        let repl: Vec<String> = indented.split('\n').map(str::to_string).collect();
        next_lines.splice((p.start_line - 1)..p.end_line, repl);
        prev_start = p.start_line;
    }
    Some(format!("{}\n", next_lines.join("\n")))
}

fn extract_fn_name(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let rest = trimmed
        .strip_prefix("pub fn ")
        .or_else(|| trimmed.strip_prefix("fn "))?;
    let name_len = rest
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
        .count();
    if name_len == 0 {
        return None;
    }
    let after = rest[name_len..].trim_start();
    after.starts_with('(').then_some(&rest[..name_len])
}

fn splice_numbered_lines_into_sketch(original_source: &str, raw_block: &str) -> Option<String> {
    let raw_lines: Vec<&str> = raw_block.lines().filter(|l| !l.trim().is_empty()).collect();
    if raw_lines.is_empty() || raw_lines.len() > 12 {
        return None;
    }
    let mut parsed: Vec<(usize, &str)> = Vec::with_capacity(raw_lines.len());
    for line in raw_lines {
        let trimmed_start = line.trim_start();
        let pipe_idx = trimmed_start.find('|')?;
        let digits = trimmed_start[..pipe_idx].trim();
        if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        let line_no = digits.parse::<usize>().ok()?;
        let after = &trimmed_start[pipe_idx + 1..];
        let content = after.strip_prefix(' ').unwrap_or(after);
        parsed.push((line_no, content));
    }
    let orig_lines = split_lines_for_diff(original_source);
    if parsed
        .iter()
        .any(|(ln, _)| *ln < 1 || *ln > orig_lines.len())
    {
        return None;
    }
    let mut next_lines: Vec<String> = orig_lines.iter().map(|s| (*s).to_string()).collect();
    for (ln, content) in parsed {
        let indent = leading_spaces(orig_lines[ln - 1]);
        next_lines[ln - 1] = if content.trim().is_empty() {
            String::new()
        } else {
            format!("{indent}{}", content.trim_start())
        };
    }
    Some(format!("{}\n", next_lines.join("\n")))
}

fn splice_append_sketch_macro(original_source: &str, snippet: &str) -> Option<String> {
    let trimmed = snippet.trim();
    if original_source.contains("sketch!(")
        || !trimmed.starts_with("sketch!(")
        || trimmed.contains('\n')
    {
        return None;
    }
    Some(format!("{}\n\n{trimmed}\n", original_source.trim_end()))
}

fn splice_function_into_sketch(original_source: &str, snippet: &str) -> Option<String> {
    if snippet.contains("sketch!(") {
        return None;
    }
    let first_line = snippet.lines().find(|l| !l.trim().is_empty())?;
    let fn_name = extract_fn_name(first_line)?;
    let orig_lines = split_lines_for_diff(original_source);
    let start_idx = orig_lines
        .iter()
        .position(|l| extract_fn_name(l) == Some(fn_name))?;

    // Single-line function signature update (e.g. `fn draw(&mut self) {`) without closing `}`.
    let non_empty: Vec<&str> = snippet.lines().filter(|l| !l.trim().is_empty()).collect();
    if non_empty.len() == 1 && non_empty[0].contains('{') && !non_empty[0].contains('}') {
        let target_indent = leading_spaces(orig_lines[start_idx]);
        let mut next_lines: Vec<String> = orig_lines.iter().map(|s| (*s).to_string()).collect();
        next_lines[start_idx] = format!("{target_indent}{}", non_empty[0].trim());
        return Some(format!("{}\n", next_lines.join("\n")));
    }

    let mut depth = 0usize;
    let mut saw_open = false;
    let mut end_idx = None;
    for (i, line) in orig_lines.iter().enumerate().skip(start_idx) {
        for ch in line.chars() {
            if ch == '{' {
                depth += 1;
                saw_open = true;
            } else if ch == '}' {
                depth = depth.saturating_sub(1);
                if saw_open && depth == 0 {
                    end_idx = Some(i);
                    break;
                }
            }
        }
        if end_idx.is_some() {
            break;
        }
    }
    let end_idx = end_idx?;

    let target_indent = leading_spaces(orig_lines[start_idx]);
    let indented = reindent_block_to_match(snippet.trim_end(), target_indent);
    let mut next_lines: Vec<String> = orig_lines[..start_idx]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    next_lines.extend(indented.split('\n').map(str::to_string));
    next_lines.extend(orig_lines[end_idx + 1..].iter().map(|s| (*s).to_string()));
    Some(format!("{}\n", next_lines.join("\n")))
}

fn splice_statement_at_error_line(
    original_source: &str,
    snippet: &str,
    error_line: usize,
    replace_count: usize,
) -> Option<String> {
    if snippet.contains("sketch!(")
        || snippet.lines().any(|l| {
            let t = l.trim_start();
            t.starts_with("use ")
                || t.starts_with("struct ")
                || t.starts_with("enum ")
                || t.starts_with("impl ")
                || t.starts_with("fn ")
                || t.starts_with("pub fn ")
        })
    {
        return None;
    }
    let snip_lines: Vec<&str> = snippet.trim_end().split('\n').collect();
    if snip_lines.is_empty() || snip_lines.len() > 6 || replace_count == 0 {
        return None;
    }
    let orig_lines = split_lines_for_diff(original_source);
    let end_line = error_line.checked_add(replace_count - 1)?;
    if error_line < 1 || end_line > orig_lines.len() {
        return None;
    }
    let target_indent = leading_spaces(orig_lines[error_line - 1]);
    let deduped = dedupe_adjacent_splice_snippet(
        snippet.trim_end(),
        &orig_lines,
        error_line - 1,
        end_line - 1,
    );
    let indented = reindent_block_to_match(&deduped, target_indent);
    let mut next_lines: Vec<String> = orig_lines[..error_line - 1]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    next_lines.extend(indented.split('\n').map(str::to_string));
    next_lines.extend(orig_lines[end_line..].iter().map(|s| (*s).to_string()));
    Some(format!("{}\n", next_lines.join("\n")))
}

fn take_ident_prefix(s: &str) -> Option<&str> {
    let mut end = 0usize;
    for (idx, ch) in s.char_indices() {
        if (idx == 0 && (ch.is_ascii_alphabetic() || ch == '_'))
            || (idx > 0 && (ch.is_ascii_alphanumeric() || ch == '_'))
        {
            end = idx + ch.len_utf8();
        } else {
            break;
        }
    }
    (end > 0).then_some(&s[..end])
}

fn line_match_key(line: &str) -> Option<String> {
    let t = line.trim();
    if t.is_empty() {
        return None;
    }
    if let Some(rest) = t.strip_prefix("let ") {
        let rest = rest.trim_start();
        let rest = rest
            .strip_prefix("mut ")
            .map(str::trim_start)
            .unwrap_or(rest);
        let ident = take_ident_prefix(rest)?;
        return Some(format!("let:{ident}"));
    }
    if let Some(rest) = t.strip_prefix("for ") {
        let rest = rest.trim_start();
        let ident = take_ident_prefix(rest)?;
        let after = rest[ident.len()..].trim_start();
        if after.starts_with("in ") || after.starts_with("in\t") {
            return Some(format!("for:{ident}"));
        }
    }
    if let Some(fn_name) = extract_fn_name(t) {
        return Some(format!("fn:{fn_name}"));
    }
    if let Some(ident) = take_ident_prefix(t) {
        let after = t[ident.len()..].trim_start();
        if after.starts_with('(') {
            return Some(format!("call:{}", ident.to_ascii_lowercase()));
        }
    }
    None
}

fn splice_matching_lines_into_sketch(
    original_source: &str,
    snippet: &str,
    error_line: Option<usize>,
) -> Option<String> {
    if snippet.contains("sketch!(") {
        return None;
    }
    let snip_lines: Vec<&str> = snippet.lines().filter(|l| !l.trim().is_empty()).collect();
    if snip_lines.is_empty() || snip_lines.len() > 6 {
        return None;
    }
    let orig_lines = split_lines_for_diff(original_source);
    let mut next_lines: Vec<String> = orig_lines.iter().map(|s| (*s).to_string()).collect();
    let mut used_indices: HashSet<usize> = HashSet::new();
    let mut matched_any = false;

    for sl in snip_lines {
        let Some(key) = line_match_key(sl) else {
            continue;
        };
        let key_norm = key.replace('_', "");
        let mut cands: Vec<usize> = Vec::new();
        for (idx, ol) in orig_lines.iter().enumerate() {
            if used_indices.contains(&idx) {
                continue;
            }
            if let Some(ok) = line_match_key(ol) {
                if ok == key || ok.replace('_', "") == key_norm {
                    cands.push(idx);
                }
            }
        }
        if cands.is_empty() {
            continue;
        }
        let target = if cands.len() == 1 {
            cands[0]
        } else if let Some(err_line) = error_line {
            *cands
                .iter()
                .min_by_key(|&&idx| (idx + 1).abs_diff(err_line))
                .expect("non-empty candidates")
        } else {
            continue;
        };
        let indent = leading_spaces(orig_lines[target]);
        next_lines[target] = format!("{indent}{}", sl.trim());
        used_indices.insert(target);
        matched_any = true;
    }

    matched_any.then(|| format!("{}\n", next_lines.join("\n")))
}

/// Builds candidate full Rust sketch sources from a CODE-mode model response,
/// supporting `REPLACE start..end` directives, numbered lines, standalone
/// `sketch!(...)` appends, function/signature splices, error-line splices,
/// matching-line splices, and complete sketch blocks.
pub fn build_code_fix_candidates(
    response_text: &str,
    splice: Option<&CodeSpliceContext<'_>>,
) -> Vec<String> {
    fn push_unique(candidates: &mut Vec<String>, cand: Option<String>) {
        if let Some(src) = cand {
            if !src.trim().is_empty() && !candidates.contains(&src) {
                candidates.push(src);
            }
        }
    }

    let answer_owned = split_thinking_output(response_text, false).answer;
    let answer_text = answer_owned.as_str();
    let mut candidates = Vec::new();
    if let Some(ctx) = splice {
        let patches = extract_replace_patches(answer_text);
        if !patches.is_empty() {
            push_unique(
                &mut candidates,
                apply_replace_patches(ctx.original_source, &patches),
            );
        }
    }

    for raw in extract_rust_code_blocks(answer_text) {
        if let Some(ctx) = splice {
            push_unique(
                &mut candidates,
                splice_numbered_lines_into_sketch(ctx.original_source, &raw),
            );
        }
        let cleaned = strip_line_number_prefixes(&raw);
        if let Some(ctx) = splice {
            push_unique(
                &mut candidates,
                splice_append_sketch_macro(ctx.original_source, &cleaned),
            );
            if !cleaned.contains("sketch!(") {
                push_unique(
                    &mut candidates,
                    splice_function_into_sketch(ctx.original_source, &cleaned),
                );
                if let Some(err_line) = ctx.error_line {
                    push_unique(
                        &mut candidates,
                        splice_statement_at_error_line(ctx.original_source, &cleaned, err_line, 1),
                    );
                    let snip_count = cleaned.trim_end().split('\n').count();
                    if (2..=6).contains(&snip_count) {
                        push_unique(
                            &mut candidates,
                            splice_statement_at_error_line(
                                ctx.original_source,
                                &cleaned,
                                err_line,
                                snip_count,
                            ),
                        );
                    }
                }
                push_unique(
                    &mut candidates,
                    splice_matching_lines_into_sketch(
                        ctx.original_source,
                        &cleaned,
                        ctx.error_line,
                    ),
                );
            }
        }
        push_unique(&mut candidates, Some(cleaned));
    }

    // Fallback for small models that emit the fixed statement in inline backticks
    // (e.g. "The fixed line is `circle(64.0, 64.0, 40.0);`.") without a triple fence.
    if candidates.is_empty() {
        if let Some(ctx) = splice {
            if let Some(err_line) = ctx.error_line {
                let mut rest = answer_text;
                while let Some(open) = rest.find('`') {
                    rest = &rest[open + 1..];
                    let Some(close) = rest.find('`') else {
                        break;
                    };
                    let inner = rest[..close].trim();
                    rest = &rest[close + 1..];
                    if !inner.contains('\n') && inner.ends_with(';') && inner.contains('(') {
                        push_unique(
                            &mut candidates,
                            splice_statement_at_error_line(ctx.original_source, inner, err_line, 1),
                        );
                    }
                }
            }
        }
    }
    candidates
}

/// Runs the CODE compile gate over a model's response using `compiler`.
///
/// Only returns [`CodeVerifyResult::Verified`] if an extracted Rust code block
/// compiles cleanly via `compiler`.
pub fn verify_code_fix_with<F>(response_text: &str, compiler: F) -> CodeVerifyResult
where
    F: FnMut(&str) -> Result<(), String>,
{
    verify_code_fix_with_context(response_text, None, compiler)
}

/// Runs the CODE compile gate with optional sketch splicing context for
/// targeted `REPLACE` / function / error-line responses.
pub fn verify_code_fix_with_context<F>(
    response_text: &str,
    splice: Option<&CodeSpliceContext<'_>>,
    mut compiler: F,
) -> CodeVerifyResult
where
    F: FnMut(&str) -> Result<(), String>,
{
    let candidates = build_code_fix_candidates(response_text, splice);
    if candidates.is_empty() {
        return CodeVerifyResult::NoBuildingFix {
            reason: "No Rust code block was found in the response.".to_string(),
        };
    }

    let mut last_err = String::new();
    for candidate in candidates {
        match compiler(&candidate) {
            Ok(()) => {
                let mut normalized = candidate;
                if !normalized.ends_with('\n') {
                    normalized.push('\n');
                }
                return CodeVerifyResult::Verified { code: normalized };
            }
            Err(err) => {
                last_err = err;
            }
        }
    }

    CodeVerifyResult::NoBuildingFix {
        reason: if last_err.is_empty() {
            "Suggested code did not compile.".to_string()
        } else {
            last_err
        },
    }
}

/// Structured result of compiling a candidate sketch (rustc + naga WGSL) without
/// touching the user's file or editor buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateCheck {
    /// `true` only when rustc and the WGSL validator both accept the candidate.
    pub builds: bool,
    /// Error diagnostics as reported by rustc or the WGSL validator, empty when `builds` is `true`.
    pub diagnostics: Vec<CompilerDiagnostic>,
    /// One-line summary used when no structured diagnostic is available.
    pub summary: String,
}

impl CandidateCheck {
    /// A passing check.
    pub fn ok() -> Self {
        Self {
            builds: true,
            diagnostics: Vec::new(),
            summary: "Builds.".to_string(),
        }
    }

    /// A failing check that has only a summary (for example, toolchain missing).
    pub fn failed(summary: impl Into<String>) -> Self {
        Self {
            builds: false,
            diagnostics: Vec::new(),
            summary: summary.into(),
        }
    }

    /// Number of error-level diagnostics (at least 1 for a failing check).
    pub fn error_count(&self) -> usize {
        if self.builds {
            return 0;
        }
        self.diagnostics
            .iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .count()
            .max(1)
    }

    /// Short `line N: message` text (first error only), matching the CODE gate message.
    pub fn first_error_text(&self) -> String {
        self.diagnostics
            .first()
            .map(|d| format!("line {}: {}", d.line_start, d.display_headline()))
            .unwrap_or_else(|| self.summary.clone())
    }

    /// Multi-line `line N: message` text listing up to `max` diagnostics.
    pub fn failure_text(&self, max: usize) -> String {
        if self.builds {
            return String::new();
        }
        if self.diagnostics.is_empty() {
            return self.summary.clone();
        }
        let mut lines: Vec<String> = self
            .diagnostics
            .iter()
            .take(max)
            .map(|d| format!("line {}: {}", d.line_start, d.display_headline()))
            .collect();
        if self.diagnostics.len() > max {
            lines.push(format!("(+{} more)", self.diagnostics.len() - max));
        }
        lines.join("\n")
    }
}

/// Compiles a candidate sketch through the editor's real `compile_sketch` path plus the
/// naga WGSL validator, returning structured diagnostics.
pub fn check_candidate_sketch(
    toolchain: &Toolchain,
    config: &CompilerConfig,
    candidate_source: &str,
) -> CandidateCheck {
    let verify_dir = config.cache_root.join("coach_verify");
    if let Err(e) = fs::create_dir_all(&verify_dir) {
        return CandidateCheck::failed(format!("Failed to prepare verify directory: {e}"));
    }
    let candidate_path = verify_dir.join("candidate.rs");
    if let Err(e) = fs::write(&candidate_path, candidate_source) {
        return CandidateCheck::failed(format!("Failed to write candidate sketch: {e}"));
    }

    match compile_sketch(toolchain, config, &candidate_path) {
        Ok(_) => {
            let wgsl_diags = crate::autocomplete::validate_wgsl_blocks(candidate_source);
            if wgsl_diags.is_empty() {
                CandidateCheck::ok()
            } else {
                CandidateCheck {
                    builds: false,
                    summary: "WGSL shader validation failed.".to_string(),
                    diagnostics: wgsl_diags,
                }
            }
        }
        Err(fail) => CandidateCheck {
            builds: false,
            diagnostics: fail.diagnostics,
            summary: fail.summary,
        },
    }
}

/// Compiles a candidate sketch string through the editor's real `compile_sketch` path.
pub fn compile_candidate_sketch(
    toolchain: &Toolchain,
    config: &CompilerConfig,
    candidate_source: &str,
) -> Result<(), String> {
    let check = check_candidate_sketch(toolchain, config, candidate_source);
    if check.builds {
        Ok(())
    } else {
        Err(check.first_error_text())
    }
}

#[derive(Debug, Deserialize)]
struct ModelsResponse {
    #[serde(default)]
    data: Option<Vec<ModelItem>>,
}

#[derive(Debug, Deserialize)]
struct ModelMeta {
    #[serde(default)]
    n_ctx: Option<usize>,
    #[serde(default)]
    context_length: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct ModelItem {
    id: String,
    #[serde(default)]
    n_ctx: Option<usize>,
    #[serde(default)]
    context_length: Option<usize>,
    #[serde(default)]
    max_model_len: Option<usize>,
    #[serde(default)]
    max_context_length: Option<usize>,
    #[serde(default)]
    context_window: Option<usize>,
    #[serde(default)]
    meta: Option<ModelMeta>,
}

impl ModelItem {
    fn reported_context_window(&self) -> Option<usize> {
        let raw = self
            .n_ctx
            .or_else(|| self.meta.as_ref().and_then(|m| m.n_ctx))
            .or(self.context_length)
            .or(self.max_model_len)
            .or(self.max_context_length)
            .or(self.context_window)
            .or_else(|| self.meta.as_ref().and_then(|m| m.context_length))?;
        (raw >= 512).then_some(raw.min(262_144))
    }
}

#[derive(Debug, Serialize)]
struct ChatCompletionOptions {
    num_ctx: usize,
}

#[derive(Debug, Serialize)]
struct ChatTemplateKwargs {
    enable_thinking: bool,
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    stream: bool,
    temperature: f32,
    frequency_penalty: f32,
    messages: Vec<ChatMessage<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<ChatCompletionOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'static str>,
}

fn strip_list_item_prefix(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    if let Some(first) = trimmed.bytes().next() {
        if matches!(first, b'-' | b'*' | b'+') {
            let rest = &trimmed[1..];
            if rest.starts_with(' ') || rest.starts_with('\t') {
                return Some(rest.trim_start());
            }
        }
        if first.is_ascii_digit() {
            let digit_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
            let after_digits = &trimmed[digit_len..];
            if let Some(rest) = after_digits
                .strip_prefix('.')
                .or_else(|| after_digits.strip_prefix(')'))
            {
                if rest.starts_with(' ') || rest.starts_with('\t') {
                    return Some(rest.trim_start());
                }
            }
        }
    }
    None
}

fn normalize_guard_block_text(text: &str, strip_list_marker: bool) -> String {
    let s = text.trim();
    let s = if strip_list_marker {
        strip_list_item_prefix(s).unwrap_or(s)
    } else {
        s
    };
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn visible_answer_start_offset(text: &str) -> Option<usize> {
    if text.contains("<think>") {
        let end_think = text.find("</think>")?;
        Some(end_think + "</think>".len())
    } else {
        Some(0)
    }
}

/// Detects when a streaming Coach reply starts repeating an earlier paragraph,
/// fenced code block, or 40+ character sentence (after normalizing whitespace,
/// case, and leading list numbering such as `6. ` vs `7. `).
///
/// Returns the byte offset where the repeated section begins (trimmed of
/// trailing whitespace before it) so the caller can stop generation and drop
/// the repeat while keeping everything before it.
pub fn detect_streaming_repeat(text: &str) -> Option<usize> {
    let visible_start = visible_answer_start_offset(text)?;
    let visible = &text[visible_start..];

    enum GuardBlockKind {
        Para,
        Code,
    }
    struct GuardBlock {
        kind: GuardBlockKind,
        start_off: usize,
        end_off: usize,
        norm: String,
        closed: bool,
    }

    let mut blocks: Vec<GuardBlock> = Vec::new();
    let mut pos = 0usize;
    let n = visible.len();
    let mut in_fence = false;
    let mut fence_start = 0usize;
    let mut fence_body: Vec<&str> = Vec::new();
    let mut para_start: Option<usize> = None;
    let mut para_end = 0usize;
    let mut para_lines: Vec<&str> = Vec::new();

    let flush_para = |blocks: &mut Vec<GuardBlock>,
                      para_start: &mut Option<usize>,
                      para_end: usize,
                      para_lines: &mut Vec<&str>,
                      closed: bool| {
        if let Some(start) = *para_start {
            if !para_lines.is_empty() {
                let joined = para_lines.join("\n");
                let norm = normalize_guard_block_text(&joined, true);
                blocks.push(GuardBlock {
                    kind: GuardBlockKind::Para,
                    start_off: visible_start + start,
                    end_off: visible_start + para_end,
                    norm,
                    closed,
                });
            }
        }
        *para_start = None;
        para_lines.clear();
    };

    while pos < n {
        let nl = visible[pos..].find('\n').map(|rel| pos + rel);
        let line_end = nl.unwrap_or(n);
        let line = &visible[pos..line_end];
        let next_pos = nl.map_or(n, |idx| idx + 1);
        let trimmed = line.trim();

        if !in_fence {
            if trimmed.starts_with("```") {
                flush_para(
                    &mut blocks,
                    &mut para_start,
                    para_end,
                    &mut para_lines,
                    true,
                );
                in_fence = true;
                fence_start = pos;
                fence_body.clear();
            } else if trimmed.is_empty() {
                flush_para(
                    &mut blocks,
                    &mut para_start,
                    para_end,
                    &mut para_lines,
                    true,
                );
            } else {
                if !para_lines.is_empty() && strip_list_item_prefix(line).is_some() {
                    flush_para(
                        &mut blocks,
                        &mut para_start,
                        para_end,
                        &mut para_lines,
                        true,
                    );
                }
                if para_start.is_none() {
                    para_start = Some(pos);
                }
                para_lines.push(line);
                para_end = line_end;
            }
        } else if trimmed == "```" {
            let joined = fence_body.join("\n");
            let norm = normalize_guard_block_text(&joined, false);
            blocks.push(GuardBlock {
                kind: GuardBlockKind::Code,
                start_off: visible_start + fence_start,
                end_off: visible_start + line_end,
                norm,
                closed: true,
            });
            in_fence = false;
            fence_body.clear();
        } else {
            fence_body.push(line);
        }
        pos = next_pos;
    }

    if in_fence && !fence_body.is_empty() {
        let joined = fence_body.join("\n");
        let norm = normalize_guard_block_text(&joined, false);
        blocks.push(GuardBlock {
            kind: GuardBlockKind::Code,
            start_off: visible_start + fence_start,
            end_off: visible_start + n,
            norm,
            closed: false,
        });
    } else {
        flush_para(
            &mut blocks,
            &mut para_start,
            para_end,
            &mut para_lines,
            false,
        );
    }

    let mut seen_paras: Vec<String> = Vec::new();
    let mut seen_codes: Vec<String> = Vec::new();
    let mut seen_sentences: HashSet<String> = HashSet::new();

    for block in blocks {
        match block.kind {
            GuardBlockKind::Para => {
                // Intra-paragraph repeated sentence check (catches single-paragraph loops).
                let slice = &text[block.start_off..block.end_off];
                let bytes = slice.as_bytes();
                let mut sent_start = 0usize;
                let mut i = 0usize;
                while i < bytes.len() {
                    let is_term = matches!(bytes[i], b'.' | b'!' | b'?')
                        && (i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace());
                    let is_nl = bytes[i] == b'\n';
                    if is_term || is_nl || i + 1 == bytes.len() {
                        let sent_end = if is_nl { i } else { i + 1 };
                        let raw_sent = &slice[sent_start..sent_end];
                        let sent_norm = normalize_guard_block_text(raw_sent, true);
                        if sent_norm.len() >= 40 {
                            if seen_sentences.contains(&sent_norm) {
                                let cut = block.start_off + sent_start;
                                return Some(text[..cut].trim_end().len());
                            }
                            if is_term {
                                seen_sentences.insert(sent_norm);
                            }
                        }
                        sent_start = i + 1;
                    }
                    i += 1;
                }

                if block.closed && block.norm.len() >= 32 {
                    if seen_paras.iter().any(|p| p == &block.norm) {
                        return Some(text[..block.start_off].trim_end().len());
                    }
                    seen_paras.push(block.norm);
                } else if !block.closed && block.norm.len() >= 48 {
                    for prev in &seen_paras {
                        if block.norm == *prev
                            || (prev.len() >= 32 && block.norm.starts_with(prev.as_str()))
                            || (block.norm.len() >= 64 && prev.starts_with(block.norm.as_str()))
                        {
                            return Some(text[..block.start_off].trim_end().len());
                        }
                    }
                }
            }
            GuardBlockKind::Code => {
                if block.closed && block.norm.len() >= 24 {
                    if seen_codes.iter().any(|c| c == &block.norm) {
                        return Some(text[..block.start_off].trim_end().len());
                    }
                    seen_codes.push(block.norm);
                } else if !block.closed && block.norm.len() >= 48 {
                    for prev in &seen_codes {
                        if block.norm == *prev
                            || (prev.len() >= 24 && block.norm.starts_with(prev.as_str()))
                            || (block.norm.len() >= 64 && prev.starts_with(block.norm.as_str()))
                        {
                            return Some(text[..block.start_off].trim_end().len());
                        }
                    }
                }
            }
        }
    }
    None
}

/// In CODE mode, returns the byte offset immediately after the closing ```` ``` ````
/// of the first fenced code block once that closing fence line is complete
/// (followed by a newline, or at EOF when `at_eof` is true).
pub fn find_first_closed_code_block_end(text: &str, at_eof: bool) -> Option<usize> {
    let visible_start = visible_answer_start_offset(text)?;
    let visible = &text[visible_start..];
    let mut pos = 0usize;
    let n = visible.len();
    let mut in_fence = false;

    while pos < n {
        let nl = visible[pos..].find('\n').map(|rel| pos + rel);
        let has_nl = nl.is_some();
        let line_end = nl.unwrap_or(n);
        let line = &visible[pos..line_end];
        let trimmed = line.trim();
        if !in_fence {
            if has_nl && line.contains("```") {
                in_fence = true;
            }
        } else if trimmed == "```" && (has_nl || at_eof) {
            return Some(visible_start + line_end);
        }
        pos = nl.map_or(n, |idx| idx + 1);
    }
    None
}

pub(crate) fn apply_stream_guard_chunk<F>(
    accumulated: &mut String,
    chunk: &str,
    mode: CoachMode,
    at_eof: bool,
    on_delta: &mut F,
) -> bool
where
    F: FnMut(&str),
{
    let prev_len = accumulated.len();
    accumulated.push_str(chunk);

    if mode == CoachMode::Code {
        if let Some(fence_end) = find_first_closed_code_block_end(accumulated, at_eof) {
            if fence_end > prev_len {
                on_delta(&accumulated[prev_len..fence_end]);
            }
            accumulated.truncate(fence_end);
            return true;
        }
    }

    if let Some(repeat_cut) = detect_streaming_repeat(accumulated) {
        if repeat_cut > prev_len {
            on_delta(&accumulated[prev_len..repeat_cut]);
        }
        accumulated.truncate(repeat_cut);
        return true;
    }

    on_delta(chunk);
    false
}

#[derive(Debug, Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Debug, Deserialize)]
struct ChatStreamChunk {
    #[serde(default)]
    choices: Vec<ChatStreamChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatStreamChoice {
    delta: Option<ChatDelta>,
    message: Option<ChatDelta>,
}

#[derive(Debug, Deserialize)]
struct ChatDelta {
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
}

fn make_agent(timeout_secs: u64, allow_redirects: bool) -> ureq::Agent {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    let mut cfg = ureq::Agent::config_builder()
        .timeout_connect(Some(CHAT_CONNECT_TIMEOUT))
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .http_status_as_error(false);
    if !allow_redirects {
        cfg = cfg.max_redirects(0);
    }
    cfg.build().into()
}

pub(crate) fn chat_stream_agent_config(allow_redirects: bool) -> ureq::config::Config {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    let mut cfg = ureq::Agent::config_builder()
        .timeout_connect(Some(CHAT_CONNECT_TIMEOUT))
        .timeout_send_request(Some(CHAT_SEND_REQUEST_TIMEOUT))
        .timeout_send_body(Some(CHAT_SEND_BODY_TIMEOUT))
        .timeout_recv_response(Some(CHAT_FIRST_TOKEN_TIMEOUT))
        .timeout_per_read(Some(CHAT_PER_READ_TIMEOUT))
        .timeout_recv_body(None)
        .timeout_global(None)
        .http_status_as_error(false);
    if !allow_redirects {
        cfg = cfg.max_redirects(0);
    }
    cfg.build()
}

fn make_chat_stream_agent(allow_redirects: bool) -> ureq::Agent {
    chat_stream_agent_config(allow_redirects).into()
}

fn classify_transport_error(
    validated: &ValidatedEndpoint,
    err: &ureq::Error,
    engine: CoachEngine,
) -> String {
    let raw = err.to_string();
    let lower = raw.to_ascii_lowercase();
    let is_tls = matches!(err, ureq::Error::Tls(_))
        || lower.contains("tls")
        || lower.contains("ssl")
        || lower.contains("certificate")
        || lower.contains("unknownissuer")
        || lower.contains("badcertificate")
        || lower.contains("notvalidforname")
        || lower.contains("rustls");
    if is_tls {
        format!("TLS error connecting to {}: {raw}", validated.base_url)
    } else {
        unreachable_server_message(&validated.base_url, &raw, engine)
    }
}

fn check_redirect_or_http_error(
    validated: &ValidatedEndpoint,
    status_code: u16,
    location: Option<&str>,
    model: Option<&str>,
    body: &str,
) -> Option<String> {
    if (300..400).contains(&status_code) {
        let loc_lower = location.unwrap_or("").to_ascii_lowercase();
        if loc_lower.contains("cloudflareaccess.com") || loc_lower.contains("/cdn-cgi/access") {
            return Some(format!(
                "Model server at {} redirected to Cloudflare Access login (HTTP {status_code}). Allow your IP or add a service token.",
                validated.base_url
            ));
        }
        return Some(format!(
            "Model server at {} returned HTTP {status_code} redirect.",
            validated.base_url
        ));
    }
    if status_code >= 400 {
        let detail = body.trim();
        let subject = match model {
            Some(m) => format!("for model '{m}'"),
            None => "for /models".to_string(),
        };
        return Some(if detail.is_empty() {
            format!(
                "Model server at {} returned HTTP {status_code} {subject}.",
                validated.base_url
            )
        } else {
            format!(
                "Model server at {} returned HTTP {status_code} {subject}: {detail}",
                validated.base_url
            )
        });
    }
    None
}

fn looks_like_html_auth_gate(content_type: &str, body: &str) -> bool {
    let ct = content_type.to_ascii_lowercase();
    let b = body.trim_start();
    let b_lower = b.to_ascii_lowercase();
    ct.contains("text/html")
        || b_lower.starts_with("<!doctype html")
        || b_lower.starts_with("<html")
        || b_lower.contains("cloudflareaccess.com")
        || b_lower.contains("cloudflare access")
}

/// Queries `GET <endpoint>/models` on the configured localhost OpenAI-compatible server.
pub fn fetch_local_models(endpoint: &str) -> Result<Vec<String>, String> {
    let base = validate_local_endpoint(endpoint)?;
    fetch_server_models(&base, &HashSet::new(), None).map(|r| r.models)
}

/// Queries `GET <endpoint>/models` on a validated local or confirmed remote OpenAI-compatible server.
///
/// Refuses to open any socket if `endpoint` is non-loopback and not present in `trusted_hosts`.
/// Optional Cloudflare Access headers are attached ONLY when `cf_auth` is bound to the exact
/// normalized host key, and redirects are disabled when credentials are present.
pub fn fetch_server_models(
    endpoint: &str,
    trusted_hosts: &HashSet<String>,
    cf_auth: Option<&CfAccessAuth>,
) -> Result<ServerModelsResult, String> {
    let validated = match check_server_endpoint_access(endpoint, trusted_hosts)? {
        EndpointAccessCheck::Allowed(v) => v,
        EndpointAccessCheck::NeedsConfirmation(v) => {
            return Err(format!(
                "Confirmation required before sending sketch code to remote host '{}'.",
                v.host_key
            ));
        }
    };
    let url = format!("{}/models", validated.base_url);
    let auth_headers = cf_auth.and_then(|a| a.headers_for_host(&validated.host_key));
    let agent = make_agent(10, auth_headers.is_none());
    let mut req = agent.get(&url).header("Accept", "application/json");
    if let Some((client_id, client_secret)) = auth_headers {
        req = req
            .header("CF-Access-Client-Id", client_id)
            .header("CF-Access-Client-Secret", client_secret);
    }
    let mut resp = req
        .call()
        .map_err(|e| classify_transport_error(&validated, &e, CoachEngine::External))?;

    let status_code = resp.status().as_u16();
    let location = resp
        .headers()
        .get("location")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();

    if status_code >= 300 {
        let body = resp.body_mut().read_to_string().unwrap_or_default();
        if let Some(err) =
            check_redirect_or_http_error(&validated, status_code, location.as_deref(), None, &body)
        {
            return Err(err);
        }
    }

    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Failed to read /models response: {e}"))?;
    if looks_like_html_auth_gate(&content_type, &body) {
        return Err(format!(
            "Model server at {} returned an HTML authentication gate instead of /models JSON (possible Cloudflare Access).",
            validated.base_url
        ));
    }
    let parsed: ModelsResponse = serde_json::from_str(&body)
        .map_err(|e| format!("Unexpected /models JSON from {}: {e}", validated.base_url))?;

    let mut ids: Vec<String> = Vec::new();
    let mut context_windows: HashMap<String, usize> = HashMap::new();
    for item in parsed.data.unwrap_or_default() {
        let id = item.id.trim().to_string();
        if id.is_empty() {
            continue;
        }
        if let Some(ctx) = item.reported_context_window() {
            context_windows.insert(id.clone(), ctx);
        }
        ids.push(id);
    }
    ids.sort();
    ids.dedup();
    Ok(ServerModelsResult {
        models: ids,
        context_windows,
    })
}

/// Streams a chat completion from a localhost OpenAI-compatible server.
pub fn stream_local_chat<F>(
    endpoint: &str,
    model: &str,
    prompt: &AssembledPrompt,
    cancel_flag: &AtomicBool,
    on_delta: F,
) -> Result<String, String>
where
    F: FnMut(&str),
{
    let base = validate_local_endpoint(endpoint)?;
    stream_server_chat(
        &base,
        &HashSet::new(),
        None,
        model,
        prompt,
        cancel_flag,
        on_delta,
    )
}

/// Streams a chat completion from `POST <endpoint>/chat/completions` on a local or confirmed
/// remote server, invoking `on_delta` for each token chunk and stopping promptly when
/// `cancel_flag` is set.
///
/// Refuses to open any socket if `endpoint` is non-loopback and not present in `trusted_hosts`.
pub fn stream_server_chat<F>(
    endpoint: &str,
    trusted_hosts: &HashSet<String>,
    cf_auth: Option<&CfAccessAuth>,
    model: &str,
    prompt: &AssembledPrompt,
    cancel_flag: &AtomicBool,
    on_delta: F,
) -> Result<String, String>
where
    F: FnMut(&str),
{
    stream_server_chat_for_engine(
        CoachEngine::External,
        endpoint,
        trusted_hosts,
        cf_auth,
        model,
        prompt,
        cancel_flag,
        on_delta,
    )
}

/// Engine-aware variant of [`stream_server_chat`] that formats transport errors according
/// to whether the active backend is the managed built-in sidecar or an external server.
#[allow(clippy::too_many_arguments)]
pub fn stream_server_chat_for_engine<F>(
    engine: CoachEngine,
    endpoint: &str,
    trusted_hosts: &HashSet<String>,
    cf_auth: Option<&CfAccessAuth>,
    model: &str,
    prompt: &AssembledPrompt,
    cancel_flag: &AtomicBool,
    mut on_delta: F,
) -> Result<String, String>
where
    F: FnMut(&str),
{
    let validated = match check_server_endpoint_access(endpoint, trusted_hosts)? {
        EndpointAccessCheck::Allowed(v) => v,
        EndpointAccessCheck::NeedsConfirmation(v) => {
            return Err(format!(
                "Confirmation required before sending sketch code to remote host '{}'.",
                v.host_key
            ));
        }
    };
    let model = model.trim();
    if model.is_empty() {
        return Err("No model selected. Pick a model from your server first.".to_string());
    }

    let url = format!("{}/chat/completions", validated.base_url);
    let options = if prompt.context_window > 0 {
        Some(ChatCompletionOptions {
            num_ctx: prompt.context_window,
        })
    } else {
        None
    };
    let mut messages: Vec<ChatMessage<'_>> = Vec::with_capacity(2 + prompt.history_messages.len());
    messages.push(ChatMessage {
        role: "system",
        content: &prompt.system_prompt,
    });
    for h in &prompt.history_messages {
        messages.push(ChatMessage {
            role: &h.role,
            content: &h.content,
        });
    }
    messages.push(ChatMessage {
        role: "user",
        content: &prompt.user_prompt,
    });

    let disable_thinking = is_thinking_capable_model(model);
    let payload = ChatCompletionRequest {
        model,
        stream: true,
        temperature: 0.2,
        frequency_penalty: COACH_FREQUENCY_PENALTY,
        messages,
        options,
        chat_template_kwargs: disable_thinking.then_some(ChatTemplateKwargs {
            enable_thinking: false,
        }),
        reasoning_effort: disable_thinking.then_some("none"),
    };
    let payload_str =
        serde_json::to_string(&payload).map_err(|e| format!("Failed to encode request: {e}"))?;

    let auth_headers = cf_auth.and_then(|a| a.headers_for_host(&validated.host_key));
    let agent = make_chat_stream_agent(auth_headers.is_none());
    let mut req = agent
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream, application/json");
    if let Some((client_id, client_secret)) = auth_headers {
        req = req
            .header("CF-Access-Client-Id", client_id)
            .header("CF-Access-Client-Secret", client_secret);
    }
    let mut resp = req
        .send(payload_str.as_str())
        .map_err(|e| classify_transport_error(&validated, &e, engine))?;

    let status_code = resp.status().as_u16();
    let location = resp
        .headers()
        .get("location")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    if status_code >= 300 {
        let body = resp.body_mut().read_to_string().unwrap_or_default();
        if let Some(err) = check_redirect_or_http_error(
            &validated,
            status_code,
            location.as_deref(),
            Some(model),
            &body,
        ) {
            return Err(err);
        }
    }

    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    if content_type.contains("text/html") {
        return Err(format!(
            "Model server at {} returned an HTML authentication gate instead of a chat stream (possible Cloudflare Access).",
            validated.base_url
        ));
    }

    let mut accumulated = String::new();
    let mut saw_reasoning_content = false;
    let reader = BufReader::new(resp.into_body().into_reader());

    if content_type.contains("application/json") && !content_type.contains("event-stream") {
        let mut raw = String::new();
        for line in reader.lines() {
            if cancel_flag.load(Ordering::Relaxed) {
                return Ok(accumulated);
            }
            let l = line.map_err(|e| format!("Stream read error: {e}"))?;
            raw.push_str(&l);
            raw.push('\n');
        }
        if let Ok(parsed) = serde_json::from_str::<ChatStreamChunk>(&raw) {
            if choice_has_reasoning_content(&parsed) {
                saw_reasoning_content = true;
            }
            if let Some(text) = extract_choice_text(&parsed) {
                let _ = apply_stream_guard_chunk(
                    &mut accumulated,
                    &text,
                    prompt.mode,
                    true,
                    &mut on_delta,
                );
            }
        }
        if accumulated.trim().is_empty() && saw_reasoning_content {
            return Err(
                "The model returned only hidden reasoning tokens and no visible answer. Disable thinking/reasoning on your local server or increase its context window."
                    .to_string(),
            );
        }
        return Ok(accumulated);
    }

    for line_res in reader.lines() {
        if cancel_flag.load(Ordering::Relaxed) {
            return Ok(accumulated);
        }
        let line = line_res.map_err(|e| format!("Stream interrupted: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            continue;
        }
        let data = if let Some(rest) = trimmed.strip_prefix("data:") {
            rest.trim()
        } else if trimmed.starts_with('{') {
            trimmed
        } else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        if let Ok(parsed) = serde_json::from_str::<ChatStreamChunk>(data) {
            if choice_has_reasoning_content(&parsed) {
                saw_reasoning_content = true;
            }
            if let Some(text) = extract_choice_text(&parsed) {
                if !text.is_empty()
                    && apply_stream_guard_chunk(
                        &mut accumulated,
                        &text,
                        prompt.mode,
                        false,
                        &mut on_delta,
                    )
                {
                    break;
                }
            }
        }
    }

    if accumulated.trim().is_empty() && saw_reasoning_content {
        return Err(
            "The model returned only hidden reasoning tokens and no visible answer. Disable thinking/reasoning on your local server or increase its context window."
                .to_string(),
        );
    }

    Ok(accumulated)
}

fn choice_has_reasoning_content(chunk: &ChatStreamChunk) -> bool {
    let Some(choice) = chunk.choices.first() else {
        return false;
    };
    let delta_has = choice
        .delta
        .as_ref()
        .and_then(|d| d.reasoning_content.as_deref())
        .is_some_and(|s| !s.is_empty());
    let msg_has = choice
        .message
        .as_ref()
        .and_then(|m| m.reasoning_content.as_deref())
        .is_some_and(|s| !s.is_empty());
    delta_has || msg_has
}

fn extract_choice_text(chunk: &ChatStreamChunk) -> Option<String> {
    let choice = chunk.choices.first()?;
    if let Some(delta) = &choice.delta {
        if let Some(content) = &delta.content {
            return Some(content.clone());
        }
    }
    if let Some(msg) = &choice.message {
        if let Some(content) = &msg.content {
            return Some(content.clone());
        }
    }
    None
}

/// Spawns a background thread to list models from `GET <endpoint>/models`.
pub fn spawn_fetch_models<F>(
    endpoint: String,
    trusted_hosts: HashSet<String>,
    cf_auth: Option<CfAccessAuth>,
    tx: mpsc::Sender<CoachEvent>,
    on_event: F,
) where
    F: Fn() + Send + 'static,
{
    let _ = thread::Builder::new()
        .name("hipparchia-coach-models".into())
        .spawn(move || {
            let result = fetch_server_models(&endpoint, &trusted_hosts, cf_auth.as_ref());
            let _ = tx.send(CoachEvent::ModelsLoaded { endpoint, result });
            on_event();
        });
}

/// Spawns a background thread to download and SHA-256 verify a curated GGUF model.
pub fn spawn_model_download<F>(
    download_id: u64,
    models_dir: PathBuf,
    model: &'static CoachBuiltinModel,
    cancel_flag: Arc<AtomicBool>,
    tx: mpsc::Sender<CoachEvent>,
    on_event: F,
) where
    F: Fn() + Send + 'static,
{
    let model_id = model.id.to_string();
    let _ = thread::Builder::new()
        .name("hipparchia-coach-download".into())
        .spawn(move || {
            let result = download_model_with_progress(&models_dir, model, &cancel_flag, |p| {
                let _ = tx.send(CoachEvent::DownloadProgress {
                    download_id,
                    model_id: model_id.clone(),
                    downloaded_bytes: p.downloaded_bytes,
                    total_bytes: p.total_bytes,
                });
                on_event();
            });
            let _ = tx.send(CoachEvent::DownloadFinished {
                download_id,
                model_id,
                result,
            });
            on_event();
        });
}

/// Spawns a background thread to start the bundled `llama-server` and wait for `/health`.
pub fn spawn_start_sidecar<F>(
    start_id: u64,
    model_id: String,
    config: SidecarStartConfig,
    cancel_flag: Arc<AtomicBool>,
    tx: mpsc::Sender<CoachEvent>,
    on_event: F,
) where
    F: Fn() + Send + 'static,
{
    let _ = thread::Builder::new()
        .name("hipparchia-coach-sidecar".into())
        .spawn(move || {
            let result = start_sidecar(&config, &cancel_flag);
            let _ = tx.send(CoachEvent::SidecarStarted {
                start_id,
                model_id,
                result,
            });
            on_event();
        });
}

/// Spawns a background thread to probe the selected CLI agent (discovery, version, auth/models).
pub fn spawn_probe_cli_tool<F>(
    probe_id: u64,
    tool: CliAgentTool,
    explicit_override: Option<PathBuf>,
    tx: mpsc::Sender<CoachEvent>,
    on_event: F,
) where
    F: Fn() + Send + 'static,
{
    let _ = thread::Builder::new()
        .name("hipparchia-coach-cli-probe".into())
        .spawn(move || {
            let outcome = probe_cli_tool(tool, explicit_override.as_deref());
            let _ = tx.send(CoachEvent::CliProbed { probe_id, outcome });
            on_event();
        });
}

/// Spawns a background streaming CLI Coach request (plus optional CODE compile gate).
#[allow(clippy::too_many_arguments)]
pub fn spawn_cli_coach_request<F>(
    request_id: u64,
    tool: CliAgentTool,
    explicit_path: Option<PathBuf>,
    cloud_opted_in: bool,
    model: String,
    conversation_key: String,
    opencode_session: SharedOpenCodeSession,
    mode: CoachMode,
    prompt: AssembledPrompt,
    toolchain: Option<Toolchain>,
    compiler_config: CompilerConfig,
    cancel_flag: Arc<AtomicBool>,
    tx: mpsc::Sender<CoachEvent>,
    on_event: F,
) where
    F: Fn() + Send + 'static,
{
    let _ = thread::Builder::new()
        .name("hipparchia-coach-cli-stream".into())
        .spawn(move || {
            if !cloud_opted_in {
                let _ = tx.send(CoachEvent::Failed {
                    request_id,
                    error: CliAgentError::OptInRequired.to_string(),
                });
                on_event();
                return;
            }

            let Some(loc) = discover_cli_binary(tool, explicit_path.as_deref()) else {
                let _ = tx.send(CoachEvent::Failed {
                    request_id,
                    error: CliAgentError::NotInstalled {
                        tool,
                        detail: format!("could not find `{}`", tool.binary_name()),
                    }
                    .to_string(),
                });
                on_event();
                return;
            };

            const MIN_REPAINT_INTERVAL: Duration = Duration::from_millis(40);
            let mut last_repaint: Option<Instant> = None;
            let backend = backend_for_tool(tool, Some(opencode_session));
            let model_opt = (!model.trim().is_empty()).then_some(model.as_str());
            let req = CliTurnRequest {
                binary: &loc.path,
                model: model_opt,
                prompt: &prompt,
                conversation_key: &conversation_key,
                timeouts: CliTimeouts::default(),
                extra_path: None,
                agent: None,
            };

            let stream_res = run_cli_coach_turn_guarded(
                cloud_opted_in,
                backend.as_ref(),
                &req,
                &cancel_flag,
                &mut |chunk| {
                    let _ = tx.send(CoachEvent::Delta {
                        request_id,
                        chunk: chunk.to_string(),
                    });
                    let now = Instant::now();
                    let should_repaint = last_repaint
                        .map(|prev| now.duration_since(prev) >= MIN_REPAINT_INTERVAL)
                        .unwrap_or(true);
                    if should_repaint {
                        last_repaint = Some(now);
                        on_event();
                    }
                },
            );

            if cancel_flag.load(Ordering::Relaxed)
                || matches!(stream_res, Err(CliAgentError::Cancelled))
            {
                let _ = tx.send(CoachEvent::Cancelled { request_id });
                on_event();
                return;
            }

            match stream_res {
                Ok(full_text) => {
                    let code_verify = if mode == CoachMode::Code {
                        let _ = tx.send(CoachEvent::VerifyingCode { request_id });
                        on_event();
                        if cancel_flag.load(Ordering::Relaxed) {
                            let _ = tx.send(CoachEvent::Cancelled { request_id });
                            on_event();
                            return;
                        }
                        let splice_ctx = CodeSpliceContext {
                            original_source: &prompt.original_sketch,
                            error_line: prompt.primary_error_line,
                        };
                        let verify = match toolchain.as_ref() {
                            Some(tc) => verify_code_fix_with_context(
                                &full_text,
                                Some(&splice_ctx),
                                |candidate| {
                                    compile_candidate_sketch(tc, &compiler_config, candidate)
                                },
                            ),
                            None => CodeVerifyResult::NoBuildingFix {
                                reason: "Rust toolchain not ready; cannot verify suggested fix."
                                    .to_string(),
                            },
                        };
                        Some(verify)
                    } else {
                        None
                    };

                    if cancel_flag.load(Ordering::Relaxed) {
                        let _ = tx.send(CoachEvent::Cancelled { request_id });
                        on_event();
                        return;
                    }

                    let _ = tx.send(CoachEvent::Finished {
                        request_id,
                        full_text,
                        code_verify,
                    });
                    on_event();
                }
                Err(err) => {
                    let _ = tx.send(CoachEvent::Failed {
                        request_id,
                        error: err.to_string(),
                    });
                    on_event();
                }
            }
        });
}

/// Spawns a background agent edit turn (CLI Agent with `[AGENT]` on, CODE mode).
///
/// Starts Hipparchia's per-turn MCP server, runs the CLI tool with only those tools,
/// streams the explanation and tool activity, and reports the staged edit. Nothing here
/// touches the editor buffer: the UI shows the diff and the user decides on `[APPLY]`.
#[allow(clippy::too_many_arguments)]
pub fn spawn_cli_agent_edit_request<F>(
    request_id: u64,
    tool: CliAgentTool,
    explicit_path: Option<PathBuf>,
    cloud_opted_in: bool,
    model: String,
    conversation_key: String,
    prompt: AssembledPrompt,
    toolbox: AgentToolbox,
    cancel_flag: Arc<AtomicBool>,
    tx: mpsc::Sender<CoachEvent>,
    on_event: F,
) where
    F: Fn() + Send + Sync + 'static,
{
    let on_event = Arc::new(on_event);
    let _ = thread::Builder::new()
        .name("hipparchia-coach-cli-agent".into())
        .spawn(move || {
            if !cloud_opted_in {
                let _ = tx.send(CoachEvent::Failed {
                    request_id,
                    error: CliAgentError::OptInRequired.to_string(),
                });
                on_event();
                return;
            }
            let Some(loc) = discover_cli_binary(tool, explicit_path.as_deref()) else {
                let _ = tx.send(CoachEvent::Failed {
                    request_id,
                    error: CliAgentError::NotInstalled {
                        tool,
                        detail: format!("could not find `{}`", tool.binary_name()),
                    }
                    .to_string(),
                });
                on_event();
                return;
            };

            const MIN_REPAINT_INTERVAL: Duration = Duration::from_millis(40);
            let mut last_repaint: Option<Instant> = None;
            // Agent turns never reuse the shared read-only OpenCode session.
            let backend = backend_for_tool(tool, None);
            let model_opt = (!model.trim().is_empty()).then_some(model.as_str());
            let req = CliTurnRequest {
                binary: &loc.path,
                model: model_opt,
                prompt: &prompt,
                conversation_key: &conversation_key,
                timeouts: AGENT_CLI_TIMEOUTS,
                extra_path: None,
                agent: None,
            };

            let activity_tx = tx.clone();
            let activity_event = Arc::clone(&on_event);
            let on_activity = Box::new(move |activity: crate::coach_agent::AgentToolActivity| {
                let _ = activity_tx.send(CoachEvent::AgentActivity {
                    request_id,
                    line: activity.line(),
                });
                activity_event();
            });

            let result = run_agent_edit_turn(
                backend.as_ref(),
                &req,
                toolbox,
                McpLimits::default(),
                &cancel_flag,
                &mut |chunk| {
                    let _ = tx.send(CoachEvent::Delta {
                        request_id,
                        chunk: chunk.to_string(),
                    });
                    let now = Instant::now();
                    let should_repaint = last_repaint
                        .map(|prev| now.duration_since(prev) >= MIN_REPAINT_INTERVAL)
                        .unwrap_or(true);
                    if should_repaint {
                        last_repaint = Some(now);
                        on_event();
                    }
                },
                on_activity,
            );

            if cancel_flag.load(Ordering::Relaxed)
                || matches!(result, Err(CliAgentError::Cancelled))
            {
                let _ = tx.send(CoachEvent::Cancelled { request_id });
                on_event();
                return;
            }
            match result {
                Ok(outcome) => {
                    let _ = tx.send(CoachEvent::AgentFinished {
                        request_id,
                        full_text: outcome.explanation,
                        staged: outcome.staged,
                    });
                }
                Err(err) => {
                    let _ = tx.send(CoachEvent::Failed {
                        request_id,
                        error: err.to_string(),
                    });
                }
            }
            on_event();
        });
}

/// Spawns a background streaming Coach request (plus optional CODE compile gate).
#[allow(clippy::too_many_arguments)]
pub fn spawn_coach_request<F>(
    request_id: u64,
    engine: CoachEngine,
    endpoint: String,
    trusted_hosts: HashSet<String>,
    cf_auth: Option<CfAccessAuth>,
    model: String,
    mode: CoachMode,
    prompt: AssembledPrompt,
    toolchain: Option<Toolchain>,
    compiler_config: CompilerConfig,
    cancel_flag: Arc<AtomicBool>,
    tx: mpsc::Sender<CoachEvent>,
    on_event: F,
) where
    F: Fn() + Send + 'static,
{
    let _ = thread::Builder::new()
        .name("hipparchia-coach-stream".into())
        .spawn(move || {
            const MIN_REPAINT_INTERVAL: Duration = Duration::from_millis(40);
            let mut last_repaint: Option<Instant> = None;
            let stream_res = stream_server_chat_for_engine(
                engine,
                &endpoint,
                &trusted_hosts,
                cf_auth.as_ref(),
                &model,
                &prompt,
                &cancel_flag,
                |chunk| {
                    let _ = tx.send(CoachEvent::Delta {
                        request_id,
                        chunk: chunk.to_string(),
                    });
                    let now = Instant::now();
                    let should_repaint = last_repaint
                        .map(|prev| now.duration_since(prev) >= MIN_REPAINT_INTERVAL)
                        .unwrap_or(true);
                    if should_repaint {
                        last_repaint = Some(now);
                        on_event();
                    }
                },
            );

            if cancel_flag.load(Ordering::Relaxed) {
                let _ = tx.send(CoachEvent::Cancelled { request_id });
                on_event();
                return;
            }

            match stream_res {
                Ok(full_text) => {
                    let code_verify = if mode == CoachMode::Code {
                        let _ = tx.send(CoachEvent::VerifyingCode { request_id });
                        on_event();
                        if cancel_flag.load(Ordering::Relaxed) {
                            let _ = tx.send(CoachEvent::Cancelled { request_id });
                            on_event();
                            return;
                        }
                        let splice_ctx = CodeSpliceContext {
                            original_source: &prompt.original_sketch,
                            error_line: prompt.primary_error_line,
                        };
                        let verify = match toolchain.as_ref() {
                            Some(tc) => verify_code_fix_with_context(
                                &full_text,
                                Some(&splice_ctx),
                                |candidate| {
                                    compile_candidate_sketch(tc, &compiler_config, candidate)
                                },
                            ),
                            None => CodeVerifyResult::NoBuildingFix {
                                reason: "Rust toolchain not ready; cannot verify suggested fix."
                                    .to_string(),
                            },
                        };
                        Some(verify)
                    } else {
                        None
                    };

                    if cancel_flag.load(Ordering::Relaxed) {
                        let _ = tx.send(CoachEvent::Cancelled { request_id });
                        on_event();
                        return;
                    }

                    let _ = tx.send(CoachEvent::Finished {
                        request_id,
                        full_text,
                        code_verify,
                    });
                    on_event();
                }
                Err(error) => {
                    let _ = tx.send(CoachEvent::Failed { request_id, error });
                    on_event();
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_prompt_replaces_code_instruction_and_example() {
        for (diagnostics, question) in [(Vec::new(), "make the circle bigger"), (Vec::new(), "")] {
            let ctx = CoachPromptContext {
                mode: CoachMode::Code,
                question: question.to_string(),
                sketch_source: "use hipparchia::prelude::*;\nfn draw() { circle(64.0, 64.0, 40.0); }\nsketch!(fn draw);\n".to_string(),
                diagnostics,
                focused_diagnostic: None,
                history: Vec::new(),
            };
            let has_question = !question.is_empty();
            let code_instruction = CoachMode::Code.system_instruction_for(false, has_question);
            let code_example = CoachMode::Code.example_reply_for(false, has_question);
            let agent = assemble_agent_prompt(&ctx, DEFAULT_COACH_CONTEXT_WINDOW);
            assert!(agent.system_prompt.contains(AGENT_MODE_INSTRUCTION));
            assert!(!agent.system_prompt.contains(code_instruction));
            assert!(!agent.system_prompt.contains(code_example));
            assert!(!agent.example_included);
            // Same grounding as CODE mode: the API card rules are still there.
            assert!(agent.system_prompt.contains("Hipparchia API Card"));
            for tool in crate::coach_agent::AGENT_TOOL_NAMES {
                assert!(AGENT_MODE_INSTRUCTION.contains(tool), "{tool}");
            }
            // The read-only CODE prompt is unchanged by agent mode.
            let code = assemble_prompt_with_budget(&ctx, DEFAULT_COACH_CONTEXT_WINDOW);
            assert!(code.system_prompt.contains(code_instruction));
            assert!(!code.system_prompt.contains(AGENT_MODE_INSTRUCTION));
        }
    }

    #[test]
    fn docs_lookup_returns_card_and_reference_pages() {
        let lookup = lookup_hipparchia_docs("highlight color blue");
        assert!(lookup.api_card.contains("Hipparchia API Card"));
        assert!(!lookup.docs.is_empty());
        assert!(lookup
            .to_text()
            .contains("Relevant Hipparchia Reference pages"));
    }
    use crate::diagnostics::DiagnosticSeverity;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn sample_rect_e0308() -> CompilerDiagnostic {
        CompilerDiagnostic {
            severity: DiagnosticSeverity::Error,
            code: Some("E0308".to_string()),
            message: "mismatched types".to_string(),
            label: Some("expected `f32`, found integer".to_string()),
            notes: vec!["help: use a float literal: `10.0`".to_string()],
            line_start: 6,
            line_end: 6,
            column_start: 14,
            column_end: 16,
            rendered: String::new(),
        }
    }

    #[test]
    fn prompt_assembly_includes_api_card_and_mode_instructions() {
        let sketch = "use hipparchia::prelude::*;\n\nfn draw() {\n    background(0);\n    fill(127);\n    rect(10, 20, 30, 40);\n}\n\nsketch!(fn draw);\n";
        let diag = sample_rect_e0308();

        for mode in CoachMode::ALL {
            let assembled = assemble_prompt(&CoachPromptContext {
                mode,
                question: String::new(),
                sketch_source: sketch.to_string(),
                diagnostics: vec![diag.clone()],
                focused_diagnostic: Some(diag.clone()),
                history: Vec::new(),
            });

            assert!(
                assembled.system_prompt.contains("Hipparchia API Card"),
                "API card must be present in system prompt"
            );
            assert!(
                assembled
                    .system_prompt
                    .contains("fn rect(x: f32, y: f32, w: f32, h: f32)"),
                "API card must contain prelude signatures"
            );
            assert!(
                assembled.system_prompt.contains("u.resolution: vec2f"),
                "API card must contain WGSL uniforms"
            );
            assert!(
                assembled.system_prompt.contains(mode.system_instruction()),
                "mode instruction for {mode:?} must be present"
            );
            // Never hard-code Qwen-specific chat template tokens.
            assert!(!assembled.system_prompt.contains("<|im_start|>"));
            assert!(!assembled.user_prompt.contains("<|im_start|>"));

            assert!(assembled.user_prompt.contains("E0308"));
            assert!(assembled.user_prompt.contains("rect(10, 20, 30, 40);"));
        }

        let hint = assemble_prompt(&CoachPromptContext {
            mode: CoachMode::Hint,
            question: String::new(),
            sketch_source: sketch.to_string(),
            diagnostics: vec![diag.clone()],
            focused_diagnostic: Some(diag),
            history: Vec::new(),
        });
        assert!(
            hint.system_prompt
                .contains("Do not write the fixed line or a code block"),
            "HINT mode must forbid writing the fixed line or code block"
        );
    }

    #[test]
    fn bm25_retrieval_picks_expected_reference_pages_for_known_errors() {
        // 1. E0308 on rect(10, 20, 30, 40)
        let rect_docs = retrieve_reference_docs(
            "E0308 mismatched types expected f32 found integer rect(10, 20, 30, 40);",
            3,
        );
        assert!(
            !rect_docs.is_empty() && rect_docs[0].slug == "rect",
            "expected rect.md first for E0308 on rect, got: {:?}",
            rect_docs.iter().map(|d| d.slug).collect::<Vec<_>>()
        );

        // 2. E0601 missing main -> sketch! reference page
        let sketch_docs = retrieve_reference_docs("E0601 `main` function not found in crate", 3);
        assert!(
            sketch_docs.iter().any(|d| d.slug == "sketch"),
            "expected sketch.md for E0601, got: {:?}",
            sketch_docs.iter().map(|d| d.slug).collect::<Vec<_>>()
        );

        // 3. WGSL PixelShader error
        let shader_docs = retrieve_reference_docs(
            "WGSL shader error in PixelShader fn shade u.time draw_shader",
            3,
        );
        assert!(
            shader_docs.iter().any(|d| d.slug == "pixel_shader"),
            "expected pixel_shader.md for WGSL error, got: {:?}",
            shader_docs.iter().map(|d| d.slug).collect::<Vec<_>>()
        );

        // 4. Dither enum error
        let dither_docs =
            retrieve_reference_docs("dither(DitherAlgorithm::Floyd, 3) invalid gray levels", 3);
        assert!(
            dither_docs.iter().any(|d| d.slug == "dither"),
            "expected dither.md, got: {:?}",
            dither_docs.iter().map(|d| d.slug).collect::<Vec<_>>()
        );
    }

    #[test]
    fn code_compile_gate_allows_apply_only_when_candidate_builds() {
        let good_reply = "Change the integer arguments to floats:\n```rust\nuse hipparchia::prelude::*;\nfn draw() {\n    rect(10.0, 20.0, 30.0, 40.0);\n}\nsketch!(fn draw);\n```\n";
        let ok = verify_code_fix_with(good_reply, |src| {
            if src.contains("rect(10.0, 20.0, 30.0, 40.0)") {
                Ok(())
            } else {
                Err("compile error".to_string())
            }
        });
        assert!(matches!(ok, CodeVerifyResult::Verified { .. }));

        let bad_reply = "Try this:\n```rust\nfn broken() { let x: u32 = \"no\"; }\n```\n";
        let fail = verify_code_fix_with(bad_reply, |_| {
            Err("line 1: [E0308] mismatched types".to_string())
        });
        assert!(matches!(fail, CodeVerifyResult::NoBuildingFix { .. }));

        let no_code_reply = "You should pass floats to rect.";
        let none = verify_code_fix_with(no_code_reply, |_| Ok(()));
        assert!(matches!(none, CodeVerifyResult::NoBuildingFix { .. }));
    }

    #[test]
    fn endpoint_validation_allows_only_localhost() {
        assert_eq!(
            validate_local_endpoint("http://localhost:11434/v1/"),
            Ok("http://localhost:11434/v1".to_string())
        );
        assert_eq!(
            validate_local_endpoint("http://127.0.0.1:8080/v1"),
            Ok("http://127.0.0.1:8080/v1".to_string())
        );
        assert_eq!(
            validate_local_endpoint("http://[::1]:1234/v1"),
            Ok("http://[::1]:1234/v1".to_string())
        );
        assert!(validate_local_endpoint("https://api.openai.com/v1").is_err());
        assert!(validate_local_endpoint("http://192.168.1.50:11434/v1").is_err());
        assert!(validate_local_endpoint("http://example.com/v1").is_err());
    }

    #[test]
    fn localhost_models_and_sse_streaming_work_against_fake_server() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");

        let server = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept");
                let req = read_http_request(&mut stream);
                if req.starts_with("GET /v1/models") {
                    let body = r#"{"object":"list","data":[{"id":"llama3.2:1b"},{"id":"qwen2.5-coder:1.5b"}]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                } else if req.starts_with("POST /v1/chat/completions") {
                    let sse = concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Use floats: \"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"`rect(10.0, 20.0, 30.0, 40.0)`.\"}}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        sse.len(),
                        sse
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                }
            }
        });

        let endpoint = format!("http://{addr}/v1");
        let models = fetch_local_models(&endpoint).expect("list models");
        assert_eq!(models, vec!["llama3.2:1b", "qwen2.5-coder:1.5b"]);

        let prompt = assemble_prompt(&CoachPromptContext {
            mode: CoachMode::Hint,
            question: "Why does rect fail?".to_string(),
            sketch_source: "rect(10, 20, 30, 40);".to_string(),
            diagnostics: vec![sample_rect_e0308()],
            focused_diagnostic: None,
            history: Vec::new(),
        });
        let cancel = AtomicBool::new(false);
        let mut chunks = Vec::new();
        let full = stream_local_chat(&endpoint, "llama3.2:1b", &prompt, &cancel, |c| {
            chunks.push(c.to_string());
        })
        .expect("stream chat");

        assert_eq!(chunks.len(), 2);
        assert_eq!(full, "Use floats: `rect(10.0, 20.0, 30.0, 40.0)`.");
        server.join().expect("server thread");
    }

    #[test]
    fn strip_line_number_prefixes_cleans_echoed_numbers() {
        let echoed =
            "  1 | use hipparchia::prelude::*;\n  2 | fn draw() {}\n  3 | sketch!(fn draw);";
        assert_eq!(
            strip_line_number_prefixes(echoed),
            "use hipparchia::prelude::*;\nfn draw() {}\nsketch!(fn draw);"
        );
        let plain = "use hipparchia::prelude::*;\nfn draw() { let x = a | b; }";
        assert_eq!(strip_line_number_prefixes(plain), plain);
    }

    #[test]
    fn real_compiler_code_gate_accepts_building_fix_and_rejects_broken_fix() {
        use crate::toolchain::{ToolchainResolver, ToolchainStatus};

        let toolchain = match ToolchainResolver::default().resolve() {
            ToolchainStatus::Ready(tc) => tc,
            other => panic!("expected wasm32-unknown-unknown toolchain, got: {other:?}"),
        };
        let temp = tempfile::tempdir().expect("tempdir");
        let config = CompilerConfig {
            cache_root: temp.path().join("cache"),
            ..CompilerConfig::default()
        };

        let good_response = "Fixed float arguments:\n```rust\nuse hipparchia::prelude::*;\n\nfn draw() {\n    background(0);\n    fill(127);\n    rect(10.0, 20.0, 30.0, 40.0);\n}\n\nsketch!(fn draw);\n```\n";
        let verified = verify_code_fix_with(good_response, |candidate| {
            compile_candidate_sketch(&toolchain, &config, candidate)
        });
        assert!(
            matches!(verified, CodeVerifyResult::Verified { .. }),
            "expected valid sketch fix to pass real compile gate, got: {verified:?}"
        );

        let broken_response = "Broken fix:\n```rust\nuse hipparchia::prelude::*;\n\nfn draw() {\n    rect(10, 20, 30, 40);\n}\n\nsketch!(fn draw);\n```\n";
        let rejected = verify_code_fix_with(broken_response, |candidate| {
            compile_candidate_sketch(&toolchain, &config, candidate)
        });
        assert!(
            matches!(rejected, CodeVerifyResult::NoBuildingFix { .. }),
            "expected broken fix to be rejected by real compile gate, got: {rejected:?}"
        );
    }

    #[test]
    fn models_response_handles_null_data_array_from_empty_ollama() {
        let parsed: ModelsResponse =
            serde_json::from_str(r#"{"object":"list","data":null}"#).expect("parse null data");
        assert!(parsed.data.unwrap_or_default().is_empty());
    }

    #[test]
    fn resolve_coach_engine_defaults_to_builtin_only_when_bundled_binary_exists() {
        assert_eq!(resolve_coach_engine(None, true), CoachEngine::BuiltIn);
        assert_eq!(
            resolve_coach_engine(Some(CoachEngine::BuiltIn), true),
            CoachEngine::BuiltIn
        );
        assert_eq!(
            resolve_coach_engine(Some(CoachEngine::External), true),
            CoachEngine::External
        );
        // Without a bundled llama-server, BuiltIn falls back to External while External and CliAgent are preserved.
        assert_eq!(resolve_coach_engine(None, false), CoachEngine::External);
        assert_eq!(
            resolve_coach_engine(Some(CoachEngine::BuiltIn), false),
            CoachEngine::External
        );
        assert_eq!(
            resolve_coach_engine(Some(CoachEngine::External), false),
            CoachEngine::External
        );
        assert_eq!(
            resolve_coach_engine(Some(CoachEngine::CliAgent), true),
            CoachEngine::CliAgent
        );
        assert_eq!(
            resolve_coach_engine(Some(CoachEngine::CliAgent), false),
            CoachEngine::CliAgent
        );
    }

    fn make_large_sketch(total_lines: usize, error_line: usize) -> String {
        let mut lines = vec![
            "use hipparchia::prelude::*;".to_string(),
            "#[derive(Default)]".to_string(),
            "struct BigSketch {".to_string(),
            "    phase: f32,".to_string(),
            "}".to_string(),
            "impl Sketch for BigSketch {".to_string(),
            "    fn setup(&mut self) {".to_string(),
            "        size(128, 128);".to_string(),
            "    }".to_string(),
            "    fn draw(&mut self) {".to_string(),
            "        background(0);".to_string(),
            "        fill(120);".to_string(),
        ];
        while lines.len() < total_lines.saturating_sub(3) {
            let line_num = lines.len() + 1;
            if line_num == error_line {
                lines
                    .push("        rect(10, 20, 30, 40); // intentional type mismatch".to_string());
            } else {
                lines.push(format!(
                    "        let step_{line_num} = ({line_num} as f32 * 0.25 + self.phase).sin();"
                ));
            }
        }
        lines.push("    }".to_string());
        lines.push("}".to_string());
        lines.push("sketch!(BigSketch);".to_string());
        lines.join("\n")
    }

    #[test]
    fn prompt_budget_never_exceeds_window_for_large_sketch_in_every_mode() {
        let sketch400 = make_large_sketch(400, 210);
        let mut diag = sample_rect_e0308();
        diag.line_start = 210;
        diag.line_end = 210;

        for context_window in [4096usize, 8192usize] {
            for mode in CoachMode::ALL {
                let prompt = assemble_prompt_with_budget(
                    &CoachPromptContext {
                        mode,
                        question: "Fix the type error in draw".to_string(),
                        sketch_source: sketch400.clone(),
                        diagnostics: vec![diag.clone()],
                        focused_diagnostic: Some(diag.clone()),
                        history: Vec::new(),
                    },
                    context_window,
                );

                let budget = prompt_token_budget(context_window, mode);
                let actual =
                    estimate_tokens(&prompt.system_prompt) + estimate_tokens(&prompt.user_prompt);
                assert!(
                    actual <= budget,
                    "mode={mode:?} ctx={context_window}: estimated {actual} > budget {budget}"
                );
                assert!(
                    actual + mode.reserved_output_tokens() <= context_window,
                    "mode={mode:?} ctx={context_window}: prompt + output reserve exceeds window"
                );
                assert_eq!(prompt.estimated_tokens, actual);

                assert!(prompt.user_prompt.contains("E0308"));
                assert!(prompt.user_prompt.contains("rect(10, 20, 30, 40);"));
                assert!(prompt.user_prompt.contains("struct BigSketch"));
                assert!(prompt.user_prompt.contains("fn draw(&mut self)"));
                assert!(prompt.user_prompt.contains("sketch!(BigSketch);"));
                if context_window == 4096 {
                    assert!(prompt.sketch_trimmed);
                    assert!(prompt.user_prompt.contains("trimmed to fit context"));
                    assert!(prompt.user_prompt.contains("omitted)"));
                }
            }
        }
    }

    #[test]
    fn priority_order_trims_docs_first_and_keeps_relevant_api_entries() {
        let sketch400 = make_large_sketch(400, 210);
        let mut diag = sample_rect_e0308();
        diag.line_start = 210;
        diag.line_end = 210;

        let tight = assemble_prompt_with_budget(
            &CoachPromptContext {
                mode: CoachMode::Code,
                question: String::new(),
                sketch_source: sketch400,
                diagnostics: vec![diag.clone()],
                focused_diagnostic: Some(diag),
                history: Vec::new(),
            },
            4096,
        );

        assert!(
            tight.retrieved_docs.len() < 3,
            "docs should be trimmed first when budget is tight"
        );
        assert!(tight.api_card_trimmed);
        assert!(tight
            .system_prompt
            .contains("fn rect(x: f32, y: f32, w: f32, h: f32)"));
        assert!(!tight.system_prompt.contains("sdf_smooth_union_exp"));
        assert!(tight.user_prompt.contains("E0308"));
        assert!(tight.user_prompt.contains("rect(10, 20, 30, 40);"));
    }

    fn read_http_request(stream: &mut std::net::TcpStream) -> String {
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let mut data = Vec::new();
        let mut buf = [0u8; 4096];
        let mut header_end: Option<usize> = None;
        let mut content_length: usize = 0;

        loop {
            if let Some(end) = header_end {
                if data.len() >= end + content_length {
                    break;
                }
            }
            match stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    data.extend_from_slice(&buf[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                            let end = pos + 4;
                            header_end = Some(end);
                            let headers = String::from_utf8_lossy(&data[..end]);
                            for line in headers.lines() {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        content_length = v.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        String::from_utf8_lossy(&data).to_string()
    }

    #[test]
    fn stream_local_chat_sends_ollama_num_ctx_and_maps_context_http_errors() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");

        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let req = read_http_request(&mut stream);
            let err_body = r#"{"error":"the request exceeds the available context size"}"#;
            let resp = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                err_body.len(),
                err_body
            );
            let _ = stream.write_all(resp.as_bytes());
            req
        });

        let prompt = assemble_prompt_with_budget(
            &CoachPromptContext {
                mode: CoachMode::Hint,
                question: "help".to_string(),
                sketch_source: "fn draw() {}".to_string(),
                diagnostics: Vec::new(),
                focused_diagnostic: None,
                history: Vec::new(),
            },
            8192,
        );
        let cancel = AtomicBool::new(false);
        let err = stream_local_chat(
            &format!("http://{addr}/v1"),
            "qwen2.5-coder:1.5b",
            &prompt,
            &cancel,
            |_| {},
        )
        .expect_err("expected HTTP 400 error");

        let captured_req = server.join().expect("server thread");
        assert!(
            captured_req.contains("\"num_ctx\":8192"),
            "expected Ollama options.num_ctx in request, got: {captured_req}"
        );

        let mapped = format_coach_error(&err, CoachEngine::External);
        assert!(mapped
            .summary
            .to_ascii_lowercase()
            .contains("context window"));
        assert!(mapped
            .details
            .as_deref()
            .unwrap_or("")
            .contains("exceeds the available context size"));
    }

    #[test]
    fn format_coach_error_maps_known_and_unknown_errors() {
        let ctx = format_coach_error(
            "ContextWindowSizeExceededError: Prompt tokens exceed context window size: 4647 > 4096",
            CoachEngine::External,
        );
        assert!(ctx.summary.to_ascii_lowercase().contains("context window"));
        assert!(!ctx.summary.contains("ContextWindowSizeExceededError"));
        assert!(ctx.details.as_deref().unwrap_or("").contains("4647"));

        let offline = format_coach_error(
            &unreachable_server_message(
                "http://localhost:11434/v1",
                "connection refused",
                CoachEngine::External,
            ),
            CoachEngine::External,
        );
        assert!(offline
            .summary
            .contains("Cannot reach the local model server"));
        assert!(offline
            .details
            .as_deref()
            .unwrap_or("")
            .contains("ollama serve"));

        let oom = format_coach_error(
            "server returned out of memory while allocating kv cache",
            CoachEngine::External,
        );
        assert!(oom.summary.to_ascii_lowercase().contains("memory"));

        let unknown = format_coach_error("unexpected internal engine panic", CoachEngine::External);
        assert!(!unknown.summary.contains("unexpected internal engine panic"));
        assert_eq!(
            unknown.details.as_deref(),
            Some("unexpected internal engine panic")
        );
    }

    #[test]
    fn explain_mode_forbids_and_strips_code_blocks() {
        let instr = CoachMode::Explain.system_instruction();
        assert!(instr.contains("plain prose"));
        assert!(instr.contains("No code blocks"));

        let mixed = "In Hipparchia, `rect()` expects `f32` values. Here's the corrected line:\n\n```rust\nrect(10.0, 20.0, 30.0, 40.0);\n```\n\nExample:\n```rust\ncircle(64.0, 64.0, 20.0);\n```\n\nSee https://timrodenbroeker.github.io/hipparchia/reference/rect/.";
        let stripped = strip_code_blocks_for_explain(mixed);
        assert!(stripped.contains("`rect()` expects `f32` values."));
        assert!(!stripped.contains("Here's the corrected line:"));
        assert!(!stripped.contains("Example:"));
        assert!(stripped.contains("reference/rect/"));
        assert!(!stripped.contains("```"));
        assert!(!stripped.contains("rect(10.0, 20.0, 30.0, 40.0);"));

        let streaming = "Explanation. Try this:\n```rust\nfn draw() {";
        assert_eq!(format_explain_response(streaming, false), "Explanation.");

        let code_only = "```rust\nfn draw() {}\n```";
        assert!(format_explain_response(code_only, true)
            .to_ascii_lowercase()
            .contains("code block instead of an explanation"));
    }

    #[test]
    fn code_mode_splices_replace_and_error_line_and_strips_failed_listings() {
        let original = [
            "use hipparchia::prelude::*;",
            "fn draw() {",
            "    background(0);",
            "    fill(127);",
            "    circle(64, 64, 40);",
            "}",
            "sketch!(fn draw);",
        ]
        .join("\n");

        let replace_reply = "Pass `f32` floats to `circle()`.\nREPLACE 5..5\n```rust\ncircle(64.0, 64.0, 40.0);\n```";
        let splice = CodeSpliceContext {
            original_source: &original,
            error_line: Some(5),
        };
        let verified = verify_code_fix_with_context(replace_reply, Some(&splice), |src| {
            if src.contains("use hipparchia::prelude::*;")
                && src.contains("    circle(64.0, 64.0, 40.0);")
                && src.contains("sketch!(fn draw);")
            {
                Ok(())
            } else {
                Err("compile error".to_string())
            }
        });
        let CodeVerifyResult::Verified { code } = verified else {
            panic!("expected REPLACE splice to verify cleanly");
        };
        let diff = format_code_diff_summary(replace_reply, &original, &code, 2);
        assert_eq!(diff.prose, "Pass `f32` floats to `circle()`.");
        assert!(!diff.prose.contains("REPLACE"));
        assert!(diff.diff_text.contains("-    circle(64, 64, 40);"));
        assert!(diff.diff_text.contains("+    circle(64.0, 64.0, 40.0);"));

        let inline_replace = "REPLACE 5:9 ... 5:9 ```rust\ncircle(64.0, 64.0, 40.0);\n```";
        let inline_cands = build_code_fix_candidates(inline_replace, Some(&splice));
        assert!(inline_cands
            .first()
            .is_some_and(|c| c.contains("    circle(64.0, 64.0, 40.0);")));
        assert_eq!(format_code_rationale(inline_replace), "");

        let single_line = "Use floats:\n```rust\ncircle(64.0, 64.0, 40.0);\n```";
        let cands = build_code_fix_candidates(single_line, Some(&splice));
        assert!(cands.iter().any(
            |c| c.contains("    circle(64.0, 64.0, 40.0);") && c.contains("sketch!(fn draw);")
        ));

        let backtick_reply = "The fixed line is `circle(64.0, 64.0, 40.0);`.";
        let bt_cands = build_code_fix_candidates(backtick_reply, Some(&splice));
        assert!(bt_cands
            .first()
            .is_some_and(|c| c.contains("    circle(64.0, 64.0, 40.0);")));

        let failed_verbose = "Convert to `f32`. Here's the corrected sketch:\n```rust\n  1 | use hipparchia::prelude::*;\n```";
        assert_eq!(format_code_rationale(failed_verbose), "Convert to `f32`.");
    }

    #[test]
    fn code_mode_diff_shows_only_changed_hunks_with_context() {
        let original = [
            "use hipparchia::prelude::*;",
            "",
            "fn draw() {",
            "    background(0);",
            "    fill(127);",
            "    rect(10, 20, 30, 40);",
            "    circle(64.0, 64.0, 20.0);",
            "    line(0.0, 0.0, 10.0, 10.0);",
            "    square(5.0, 5.0, 12.0);",
            "}",
            "",
            "sketch!(fn draw);",
        ]
        .join("\n");
        let updated = original.replace("rect(10, 20, 30, 40);", "rect(10.0, 20.0, 30.0, 40.0);");

        let hunks = compute_line_diff(&original, &updated, 2);
        assert_eq!(hunks.len(), 1);
        assert_eq!(hunks[0].header, "@@ -4,5 +4,5 @@");

        let summary = format_code_diff_summary(
            &format!("Changed `rect()` args to floats.\n```rust\n{updated}\n```"),
            &original,
            &updated,
            2,
        );
        assert_eq!(summary.prose, "Changed `rect()` args to floats.");
        assert!(summary.diff_text.contains("-    rect(10, 20, 30, 40);"));
        assert!(summary
            .diff_text
            .contains("+    rect(10.0, 20.0, 30.0, 40.0);"));
        assert!(summary.diff_text.contains("     fill(127);"));
        assert!(summary.diff_text.contains("     circle(64.0, 64.0, 20.0);"));
        assert!(!summary.diff_text.contains("sketch!(fn draw);"));
        assert!(!summary.diff_text.contains("use hipparchia"));

        let identical = format_code_diff_summary("Same", &original, &original, 2);
        assert!(identical.hunks.is_empty());
        assert_eq!(identical.diff_text, "(No lines changed.)");
    }

    #[test]
    fn code_splice_drops_adjacent_duplicate_statements() {
        let original = [
            "use hipparchia::prelude::*;",
            "fn draw() {",
            "    push();",
            "    fill(127);",
            "    circle(x, 64.0, 40);",
            "    pop();",
            "}",
            "sketch!(fn draw);",
        ]
        .join("\n");
        let splice = CodeSpliceContext {
            original_source: &original,
            error_line: Some(5),
        };

        // Same-line leading duplicate (`fill(127);` is already on line 4)
        let same_line_lead = "Fix line 5: `fill(127); circle(x, 64.0, 40.0);`.";
        let cands1 = build_code_fix_candidates(same_line_lead, Some(&splice));
        assert_eq!(cands1.len(), 1);
        assert_eq!(
            cands1[0].matches("fill(127);").count(),
            1,
            "fill(127) must not be duplicated"
        );
        let diff1 = format_code_diff_summary(same_line_lead, &original, &cands1[0], 1);
        assert!(diff1.diff_text.contains("-    circle(x, 64.0, 40);"));
        assert!(diff1.diff_text.contains("+    circle(x, 64.0, 40.0);"));
        assert!(!diff1.diff_text.contains("+    fill(127);"));

        // Multi-line leading & trailing duplicates with extra whitespace
        let multi_line_overlap = "```rust\n  fill(127);  \n  circle(x, 64.0, 40.0);\n  pop();\n```";
        let cands2 = build_code_fix_candidates(multi_line_overlap, Some(&splice));
        assert_eq!(cands2[0].matches("fill(127);").count(), 1);
        assert_eq!(cands2[0].matches("pop();").count(), 1);
        assert!(cands2[0].contains("    circle(x, 64.0, 40.0);"));

        // Same-line trailing duplicate (`pop();` already on line 6) via REPLACE 5..5
        let replace_trail = "REPLACE 5..5\n```rust\ncircle(x, 64.0, 40.0);   pop();\n```";
        let cands3 = build_code_fix_candidates(replace_trail, Some(&splice));
        assert_eq!(cands3[0].matches("pop();").count(), 1);
        let diff3 = format_code_diff_summary(replace_trail, &original, &cands3[0], 1);
        assert!(diff3.diff_text.contains("-    circle(x, 64.0, 40);"));
        assert!(diff3.diff_text.contains("+    circle(x, 64.0, 40.0);"));
    }

    #[test]
    fn prompt_history_keeps_newest_exchanges_and_drops_oldest_within_budget() {
        let sketch = "use hipparchia::prelude::*;\nfn draw() { circle(64.0, 64.0, 30.0); }\nsketch!(fn draw);\n";
        let history: Vec<CoachHistoryTurn> = (1..=25)
            .map(|i| CoachHistoryTurn {
                user: format!("Question {i}: explain detail {i} about dithering and circles."),
                assistant: format!(
                    "<think>internal {i}</think>Answer {i}: {}",
                    "dither gradient circle detail ".repeat(25)
                ),
            })
            .collect();

        for mode in CoachMode::ALL {
            let prompt = assemble_prompt_with_budget(
                &CoachPromptContext {
                    mode,
                    question: "What about the circle?".to_string(),
                    sketch_source: sketch.to_string(),
                    diagnostics: Vec::new(),
                    focused_diagnostic: None,
                    history: history.clone(),
                },
                4096,
            );
            let budget = prompt_token_budget(4096, mode);
            assert!(
                prompt.estimated_tokens <= budget,
                "mode={mode:?}: estimated {} > budget {budget}",
                prompt.estimated_tokens
            );
            assert!(prompt.history_messages.len() >= 2);
            assert_eq!(prompt.history_messages.len() % 2, 0);
            assert!(prompt.history_messages.len() < history.len() * 2);

            let last_u = &prompt.history_messages[prompt.history_messages.len() - 2];
            let last_a = &prompt.history_messages[prompt.history_messages.len() - 1];
            assert_eq!(last_u.role, "user");
            assert_eq!(last_a.role, "assistant");
            assert!(last_u.content.contains("Question 25:"));
            assert!(last_a.content.contains("Answer 25:"));
            assert!(!last_a.content.contains("<think>"));
            assert!(!prompt
                .history_messages
                .iter()
                .any(|m| m.content.contains("Question 1:")));
        }
    }

    #[test]
    fn stream_local_chat_disables_thinking_for_qwen3_and_sends_history_messages() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");

        let server = thread::spawn(move || {
            let mut captured = Vec::new();
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept");
                captured.push(read_http_request(&mut stream));
                let sse =
                    "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse.len(),
                    sse
                );
                let _ = stream.write_all(resp.as_bytes());
            }
            captured
        });

        let prompt = assemble_prompt(&CoachPromptContext {
            mode: CoachMode::Hint,
            question: "What about the circle?".to_string(),
            sketch_source: "fn draw() { circle(64.0, 64.0, 30.0); }".to_string(),
            diagnostics: Vec::new(),
            focused_diagnostic: None,
            history: vec![CoachHistoryTurn {
                user: "How does dithering work?".to_string(),
                assistant: "It uses Floyd-Steinberg.".to_string(),
            }],
        });
        let cancel = AtomicBool::new(false);
        let endpoint = format!("http://{addr}/v1");

        // 1. Thinking-capable model (Qwen3.5): sends chat_template_kwargs + reasoning_effort
        stream_local_chat(&endpoint, "qwen3.5-2b", &prompt, &cancel, |_| {}).expect("qwen3.5 chat");
        // 2. Non-thinking model (Qwen2.5-Coder): omits thinking kwargs
        stream_local_chat(&endpoint, "qwen2.5-coder:1.5b", &prompt, &cancel, |_| {})
            .expect("qwen2.5 chat");

        let reqs = server.join().expect("server thread");
        assert!(
            reqs[0].contains("\"enable_thinking\":false"),
            "expected enable_thinking:false for qwen3.5, got: {}",
            reqs[0]
        );
        assert!(
            reqs[0].contains("\"reasoning_effort\":\"none\""),
            "expected reasoning_effort:none for qwen3.5, got: {}",
            reqs[0]
        );
        assert!(
            reqs[0].contains("How does dithering work?")
                && reqs[0].contains("It uses Floyd-Steinberg."),
            "expected prior history messages in payload"
        );
        assert!(
            !reqs[1].contains("enable_thinking"),
            "non-thinking model must not receive enable_thinking"
        );
        assert!(
            !reqs[1].contains("reasoning_effort"),
            "non-thinking model must not receive reasoning_effort"
        );
    }

    #[test]
    fn estimate_tokens_stays_above_recorded_real_tokenizer_counts() {
        // Empirical prompt_tokens recorded on `01_circle_int_literals` (HINT, 9,708 bytes):
        // Gemma 4 = 4,049; Ministral 3 = 3,853; Qwen3.5 = 3,836; Qwen2.5 = 3,751.
        let synthetic_9708 = "a".repeat(9_708);
        let est_9708 = estimate_tokens(&synthetic_9708);
        for (model, real_tokens) in [
            ("Gemma 4", 4_049usize),
            ("Ministral 3", 3_853),
            ("Qwen3.5", 3_836),
            ("Qwen2.5", 3_751),
        ] {
            assert!(
                est_9708 >= real_tokens,
                "estimate_tokens ({est_9708}) underestimated {model} ({real_tokens})"
            );
        }

        // Also check real assembled prompts (dense Rust/WGSL code + API card) stay well above
        // the tightest observed 2.40 bytes/token rate (Gemma 4).
        let sketch = "use hipparchia::prelude::*;\nfn draw() {\n    background(0);\n    fill(127);\n    circle(64, 64, 40);\n}\nsketch!(fn draw);\n";
        let prompt = assemble_prompt_with_budget(
            &CoachPromptContext {
                mode: CoachMode::Hint,
                question: String::new(),
                sketch_source: sketch.to_string(),
                diagnostics: vec![CompilerDiagnostic {
                    severity: DiagnosticSeverity::Error,
                    code: Some("E0308".to_string()),
                    message: "arguments to this function are incorrect".to_string(),
                    label: None,
                    notes: vec!["help: use a float literal".to_string()],
                    line_start: 5,
                    line_end: 5,
                    column_start: 5,
                    column_end: 11,
                    rendered: String::new(),
                }],
                focused_diagnostic: None,
                history: Vec::new(),
            },
            8192,
        );
        let total_bytes = prompt.system_prompt.len() + prompt.user_prompt.len();
        let worst_case_real_tokens = (total_bytes * 100).div_ceil(240);
        assert!(
            prompt.estimated_tokens >= worst_case_real_tokens,
            "estimated {} < worst-case real {} for {} bytes",
            prompt.estimated_tokens,
            worst_case_real_tokens,
            total_bytes
        );
    }

    #[test]
    fn trimmed_api_card_matches_processing_camel_case_identifiers() {
        let sketch = [
            "use hipparchia::prelude::*;",
            "",
            "fn draw() {",
            "    background(0);",
            "    rectMode(CENTER);",
            "    noFill();",
            "    stroke(127);",
            "    strokeWeight(2.0);",
            "    rect(64.0, 64.0, 60.0, 40.0);",
            "}",
            "",
            "sketch!(fn draw);",
        ]
        .join("\n");
        let diags = vec![
            CompilerDiagnostic {
                severity: DiagnosticSeverity::Error,
                code: Some("E0425".to_string()),
                message: "cannot find function `rectMode` in this scope".to_string(),
                label: None,
                notes: Vec::new(),
                line_start: 5,
                line_end: 5,
                column_start: 5,
                column_end: 13,
                rendered: String::new(),
            },
            CompilerDiagnostic {
                severity: DiagnosticSeverity::Error,
                code: Some("E0425".to_string()),
                message: "cannot find function `noFill` in this scope".to_string(),
                label: None,
                notes: Vec::new(),
                line_start: 6,
                line_end: 6,
                column_start: 5,
                column_end: 11,
                rendered: String::new(),
            },
            CompilerDiagnostic {
                severity: DiagnosticSeverity::Error,
                code: Some("E0425".to_string()),
                message: "cannot find function `strokeWeight` in this scope".to_string(),
                label: None,
                notes: Vec::new(),
                line_start: 8,
                line_end: 8,
                column_start: 5,
                column_end: 17,
                rendered: String::new(),
            },
        ];

        // Force trimmed API card at 4K CODE budget.
        let prompt = assemble_prompt_with_budget(
            &CoachPromptContext {
                mode: CoachMode::Code,
                question: String::new(),
                sketch_source: sketch,
                diagnostics: diags.clone(),
                focused_diagnostic: Some(diags[0].clone()),
                history: Vec::new(),
            },
            4096,
        );
        assert!(
            prompt.api_card_trimmed,
            "expected trimmed API card at 4K CODE"
        );
        assert!(
            prompt
                .system_prompt
                .contains("fn rect_mode(mode: RectMode)"),
            "trimmed API card must keep rect_mode for rectMode"
        );
        assert!(
            prompt.system_prompt.contains("fn no_fill()"),
            "trimmed API card must keep no_fill for noFill"
        );
        assert!(
            prompt.system_prompt.contains("fn stroke_weight(w: f32)"),
            "trimmed API card must keep stroke_weight for strokeWeight"
        );
    }

    #[test]
    fn api_card_documents_highlight_and_fill_override_rule() {
        let lower = COACH_API_CARD.to_ascii_lowercase();
        assert!(
            lower.contains("highlight")
                && lower.contains("spot color")
                && lower.contains("fill()")
                && lower.contains("override"),
            "COACH_API_CARD must clarify highlight() sets fill to spot color and fill() overrides it"
        );
    }

    #[test]
    fn bm25_retrieval_fixes_bakeoff_cases_and_reserves_doc_in_4k_code_mode() {
        // Case 01: `circle(64, 64, 40);` with E0308 must rank `circle` #1 (not `ellipse_mode`).
        let circle_sketch = "use hipparchia::prelude::*;\n\nfn draw() {\n    background(0);\n    fill(127);\n    circle(64, 64, 40);\n}\n\nsketch!(fn draw);\n";
        let circle_diag = CompilerDiagnostic {
            severity: DiagnosticSeverity::Error,
            code: Some("E0308".to_string()),
            message: "arguments to this function are incorrect".to_string(),
            label: None,
            notes: vec!["help: use a float literal".to_string()],
            line_start: 6,
            line_end: 6,
            column_start: 5,
            column_end: 11,
            rendered: String::new(),
        };
        let circle_prompt = assemble_prompt_with_budget(
            &CoachPromptContext {
                mode: CoachMode::Code,
                question: String::new(),
                sketch_source: circle_sketch.to_string(),
                diagnostics: vec![circle_diag.clone()],
                focused_diagnostic: Some(circle_diag),
                history: Vec::new(),
            },
            4096,
        );
        assert!(
            !circle_prompt.retrieved_docs.is_empty(),
            "4K CODE mode must reserve room for at least one reference page"
        );
        assert_eq!(
            circle_prompt.retrieved_docs[0].slug,
            "circle",
            "01_circle_int_literals must retrieve `circle` first, got: {:?}",
            circle_prompt
                .retrieved_docs
                .iter()
                .map(|d| d.slug)
                .collect::<Vec<_>>()
        );

        // Case 24: "Why is my square rotating so slowly?" must rank `rotate` #1.
        let rotate_sketch = "use hipparchia::prelude::*;\n\nfn draw() {\n    background(0);\n    rect_mode(RectMode::Center);\n    translate(64.0, 64.0);\n    let angle = frame_count() as f32 * 0.05;\n    rotate(angle);\n    fill(127);\n    square(0.0, 0.0, 48.0);\n}\n\nsketch!(fn draw);\n";
        let rotate_prompt = assemble_prompt_with_budget(
            &CoachPromptContext {
                mode: CoachMode::Hint,
                question: "Why is my square rotating so slowly?".to_string(),
                sketch_source: rotate_sketch.to_string(),
                diagnostics: Vec::new(),
                focused_diagnostic: None,
                history: Vec::new(),
            },
            4096,
        );
        assert_eq!(
            rotate_prompt.retrieved_docs.first().map(|d| d.slug),
            Some("rotate"),
            "24_ask_degrees_vs_radians must retrieve `rotate` first, got: {:?}",
            rotate_prompt
                .retrieved_docs
                .iter()
                .map(|d| d.slug)
                .collect::<Vec<_>>()
        );

        // Case 04: E0601 missing `main` in stateless sketch must rank `sketch` #1 (not `run`).
        let stateless_sketch = "use hipparchia::prelude::*;\n\nfn draw() {\n    background(10);\n    fill(120);\n    circle(64.0, 64.0, 48.0);\n}\n";
        let e0601 = CompilerDiagnostic {
            severity: DiagnosticSeverity::Error,
            code: Some("E0601".to_string()),
            message: "`main` function not found in crate `hipparchia_user_sketch`".to_string(),
            label: Some("consider adding a `main` function to `src/main.rs`".to_string()),
            notes: Vec::new(),
            line_start: 7,
            line_end: 7,
            column_start: 2,
            column_end: 2,
            rendered: String::new(),
        };
        let e0601_prompt = assemble_prompt_with_budget(
            &CoachPromptContext {
                mode: CoachMode::Code,
                question: String::new(),
                sketch_source: stateless_sketch.to_string(),
                diagnostics: vec![e0601.clone()],
                focused_diagnostic: Some(e0601),
                history: Vec::new(),
            },
            4096,
        );
        assert_eq!(
            e0601_prompt.retrieved_docs.first().map(|d| d.slug),
            Some("sketch"),
            "04_missing_sketch_stateless must retrieve `sketch` first, got: {:?}",
            e0601_prompt
                .retrieved_docs
                .iter()
                .map(|d| d.slug)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn real_compiler_code_gate_rejects_broken_wgsl_and_accepts_valid_wgsl() {
        use crate::toolchain::{ToolchainResolver, ToolchainStatus};

        let toolchain = match ToolchainResolver::default().resolve() {
            ToolchainStatus::Ready(tc) => tc,
            other => panic!("expected wasm32-unknown-unknown toolchain, got: {other:?}"),
        };
        let temp = tempfile::tempdir().expect("tempdir");
        let config = CompilerConfig {
            cache_root: temp.path().join("cache"),
            ..CompilerConfig::default()
        };

        let broken_wgsl_reply = concat!(
            "Return a vec3f:\n```rust\n",
            "use hipparchia::prelude::*;\n\n",
            "#[derive(Default)]\nstruct S { shader: PixelShader }\n",
            "impl Sketch for S {\n",
            "    fn setup(&mut self) {\n",
            "        self.shader = PixelShader::new(r#\"\n",
            "            fn shade(uv: vec2f, color: vec4f) -> vec4f {\n",
            "                return vec3f(uv.x, uv.y, 0.0);\n",
            "            }\n",
            "        \"#);\n",
            "    }\n",
            "    fn draw(&mut self) { draw_shader(&self.shader); }\n",
            "}\n",
            "sketch!(S);\n```\n",
        );
        let rejected = verify_code_fix_with(broken_wgsl_reply, |candidate| {
            compile_candidate_sketch(&toolchain, &config, candidate)
        });
        match rejected {
            CodeVerifyResult::NoBuildingFix { reason } => {
                assert!(
                    reason.contains("[WGSL]")
                        && reason.to_ascii_lowercase().contains("does not match"),
                    "expected WGSL naga root cause in rejection reason, got: {reason}"
                );
            }
            other => panic!("expected broken WGSL to fail CODE gate, got: {other:?}"),
        }

        let valid_wgsl_reply = broken_wgsl_reply.replace(
            "return vec3f(uv.x, uv.y, 0.0);",
            "return vec4f(uv.x, uv.y, 0.0, 1.0);",
        );
        let accepted = verify_code_fix_with(&valid_wgsl_reply, |candidate| {
            compile_candidate_sketch(&toolchain, &config, candidate)
        });
        assert!(
            matches!(accepted, CodeVerifyResult::Verified { .. }),
            "expected valid WGSL sketch to pass CODE gate, got: {accepted:?}"
        );
    }

    #[test]
    fn stream_local_chat_ignores_reasoning_content_and_errors_when_starved() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");

        let server = thread::spawn(move || {
            let mut captured = Vec::new();
            for idx in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept");
                captured.push(read_http_request(&mut stream));
                let sse = if idx == 0 {
                    // Mix of reasoning_content + visible content: reasoning must be ignored.
                    concat!(
                        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"internal chain of thought\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Use `64.0` instead of `64`.\"}}]}\n\n",
                        "data: [DONE]\n\n"
                    )
                } else {
                    // Only reasoning_content and no visible content: must return an actionable error.
                    concat!(
                        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"ran out of budget thinking\"}}]}\n\n",
                        "data: [DONE]\n\n"
                    )
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse.len(),
                    sse
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
            captured
        });

        let prompt = assemble_prompt(&CoachPromptContext {
            mode: CoachMode::Hint,
            question: "Why does circle fail?".to_string(),
            sketch_source: "fn draw() { circle(64, 64, 40); }".to_string(),
            diagnostics: Vec::new(),
            focused_diagnostic: None,
            history: Vec::new(),
        });
        assert_eq!(prompt.context_window, 8192);
        let cancel = AtomicBool::new(false);
        let endpoint = format!("http://{addr}/v1");

        let mut streamed = String::new();
        let reply = stream_local_chat(&endpoint, "gemma4:e2b", &prompt, &cancel, |chunk| {
            streamed.push_str(chunk);
        })
        .expect("stream with reasoning_content + content");
        assert_eq!(reply, "Use `64.0` instead of `64`.");
        assert_eq!(streamed, reply);
        assert!(!reply.contains("internal chain of thought"));

        let err = stream_local_chat(&endpoint, "gemma4:e2b", &prompt, &cancel, |_| {})
            .expect_err("reasoning-only reply must error");
        let mapped = format_coach_error(&err, CoachEngine::External);
        assert!(mapped.summary.to_ascii_lowercase().contains("reasoning"));

        let reqs = server.join().expect("server thread");
        assert!(reqs[0].contains("\"num_ctx\":8192"), "got: {}", reqs[0]);
        assert!(
            reqs[0].contains("\"enable_thinking\":false"),
            "got: {}",
            reqs[0]
        );
        assert!(
            reqs[0].contains("\"reasoning_effort\":\"none\""),
            "got: {}",
            reqs[0]
        );
    }

    #[test]
    fn ask_mode_and_clean_build_status_handle_no_problem_bouncing_ball_case() {
        let variables_sketch = include_str!("../../../examples/variables.rs");
        let user_msg = "the canvas is white and the ball is bouncing correctly in black. that's the intended render, so there is no issues";

        let prompt = assemble_prompt(&CoachPromptContext {
            mode: CoachMode::Ask,
            question: user_msg.to_string(),
            sketch_source: variables_sketch.to_string(),
            diagnostics: Vec::new(),
            focused_diagnostic: None,
            history: Vec::new(),
        });

        assert!(
            prompt.system_prompt.contains("Mode: ASK"),
            "ASK prompt must use Mode: ASK"
        );
        assert!(
            prompt.system_prompt.contains("Trust their description")
                && prompt.system_prompt.contains("nothing needs fixing"),
            "system prompt must instruct trusting user output description and not inventing bugs"
        );
        assert!(
            prompt
                .user_prompt
                .to_ascii_lowercase()
                .contains("the sketch compiles and runs with no errors"),
            "0-problem user prompt must explicitly state sketch compiles and runs with no errors, got: {}",
            prompt.user_prompt
        );
        assert!(prompt.user_prompt.contains(user_msg));
    }

    #[test]
    fn hint_mode_forbids_and_strips_full_code_blocks_keeping_at_most_one_liner() {
        let instr = CoachMode::Hint.system_instruction();
        assert!(instr.contains("Do not write the fixed line or a code block"));

        let full_dump = concat!(
            "Everything looks fine, but try moving `circle()`. Here is the updated sketch:\n\n",
            "```rust\n",
            "use hipparchia::prelude::*;\n",
            "fn draw() {\n",
            "    background(120);\n",
            "    circle(64.0, 64.0, 16.0);\n",
            "}\n",
            "sketch!(fn draw);\n",
            "```\n\n",
            "See https://timrodenbroeker.github.io/hipparchia/reference/circle/."
        );
        let stripped = format_hint_response(full_dump, true);
        assert!(stripped.contains("try moving `circle()`."));
        assert!(!stripped.contains("Here is the updated sketch:"));
        assert!(!stripped.contains("use hipparchia::prelude::*;"));
        assert!(!stripped.contains("sketch!(fn draw);"));
        assert!(stripped.contains("reference/circle/"));

        // A concise single-line snippet IS allowed (at most one).
        let one_liner = "Pass `f32` values to `circle()`:\n```rust\ncircle(64.0, 64.0, 40.0);\n```\nSee https://timrodenbroeker.github.io/hipparchia/reference/circle/.";
        let kept = format_hint_response(one_liner, true);
        assert!(kept.contains("circle(64.0, 64.0, 40.0);"));

        // Unclosed fence while streaming stays hidden so full dumps never flash on screen.
        let streaming = "Check the types. Here is the fix:\n```rust\nuse hipparchia::prelude::*;";
        assert_eq!(format_hint_response(streaming, false), "Check the types.");

        // Code-only reply gets a clean fallback note once finished.
        let code_only = "```rust\nfn draw() {\n    circle(64.0, 64.0, 40.0);\n}\n```";
        assert!(format_hint_response(code_only, true)
            .to_ascii_lowercase()
            .contains("full code block instead of a short hint"));
    }

    #[test]
    fn remote_endpoint_validation_loopback_detection_and_normalization() {
        // Loopback addresses (no notice required)
        let lh = validate_server_endpoint("http://localhost:11434/v1/").expect("localhost");
        assert!(lh.is_loopback);
        assert_eq!(lh.base_url, "http://localhost:11434/v1");
        assert_eq!(lh.host_key, "localhost:11434");

        let ip4 = validate_server_endpoint("http://127.0.0.1:8080/v1").expect("127.0.0.1");
        assert!(ip4.is_loopback);
        assert_eq!(ip4.host_key, "127.0.0.1:8080");

        let ip4_other = validate_server_endpoint("http://127.0.1.2:11434").expect("127.0.1.2");
        assert!(ip4_other.is_loopback);
        assert_eq!(ip4_other.base_url, "http://127.0.1.2:11434/v1");

        let ip6 = validate_server_endpoint("http://[::1]:1234/v1").expect("::1");
        assert!(ip6.is_loopback);
        assert_eq!(ip6.host_key, "[::1]:1234");

        let sub_lh =
            validate_server_endpoint("https://ollama.localhost/v1").expect("sub.localhost");
        assert!(sub_lh.is_loopback);

        // Non-loopback remote URLs (http and https)
        let https_bare =
            validate_server_endpoint("https://Ollama.Example.COM").expect("bare https");
        assert!(!https_bare.is_loopback);
        assert_eq!(https_bare.scheme, EndpointScheme::Https);
        assert_eq!(https_bare.host_key, "ollama.example.com");
        assert_eq!(https_bare.base_url, "https://ollama.example.com/v1");

        let https_default_port =
            validate_server_endpoint("https://ollama.example.com:443/v1/").expect("443 stripped");
        assert_eq!(https_default_port.host_key, "ollama.example.com");
        assert_eq!(https_default_port.base_url, "https://ollama.example.com/v1");

        let lan = validate_server_endpoint("http://192.168.1.50:11434").expect("LAN IP");
        assert!(!lan.is_loopback);
        assert_eq!(lan.host_key, "192.168.1.50:11434");
        assert_eq!(lan.base_url, "http://192.168.1.50:11434/v1");

        let custom_path = validate_server_endpoint("https://proxy.example.com:8443/openai/v1/")
            .expect("custom path");
        assert!(!custom_path.is_loopback);
        assert_eq!(custom_path.host_key, "proxy.example.com:8443");
        assert_eq!(
            custom_path.base_url,
            "https://proxy.example.com:8443/openai/v1"
        );

        let zero_addr = validate_server_endpoint("http://0.0.0.0:11434/v1").expect("0.0.0.0");
        assert!(!zero_addr.is_loopback);

        let remote_v6 =
            validate_server_endpoint("http://[2001:db8::1]:11434/v1").expect("remote ipv6");
        assert!(!remote_v6.is_loopback);
        assert_eq!(remote_v6.host_key, "[2001:db8::1]:11434");

        // Invalid URLs rejected
        assert!(validate_server_endpoint("").is_err());
        assert!(validate_server_endpoint("ftp://ollama.example.com/v1").is_err());
        assert!(validate_server_endpoint("https://user:pass@ollama.example.com/v1").is_err());
        assert!(validate_server_endpoint("https://ollama.example.com/v1?foo=bar").is_err());
        assert!(validate_server_endpoint("https://ollama.example.com/v1#frag").is_err());
        assert!(validate_server_endpoint("https://ollama.example.com:0/v1").is_err());
        assert!(validate_server_endpoint("https://ollama.example.com/v1 extra").is_err());
        assert!(validate_server_endpoint("http://::1:11434/v1").is_err());
    }

    #[test]
    fn remote_confirmation_gate_blocks_untrusted_hosts_and_remembers_per_host() {
        let mut trusted = HashSet::new();

        // Loopback allowed immediately with no confirmation
        assert!(matches!(
            check_server_endpoint_access("http://localhost:11434/v1", &trusted),
            Ok(EndpointAccessCheck::Allowed(_))
        ));

        // Remote host A requires confirmation first
        let check_a = check_server_endpoint_access("https://ollama-a.example.com/v1", &trusted)
            .expect("valid url");
        assert!(matches!(check_a, EndpointAccessCheck::NeedsConfirmation(_)));

        // Direct fetch/stream calls refuse to open any socket before confirmation
        let err_models = fetch_server_models("http://192.0.2.10:11434/v1", &trusted, None)
            .expect_err("must block untrusted host before connecting");
        assert!(err_models.contains("Confirmation required"));
        let prompt = assemble_prompt(&CoachPromptContext {
            mode: CoachMode::Hint,
            question: "help".to_string(),
            sketch_source: "fn draw() {}".to_string(),
            diagnostics: Vec::new(),
            focused_diagnostic: None,
            history: Vec::new(),
        });
        let cancel = AtomicBool::new(false);
        let err_chat = stream_server_chat(
            "http://192.0.2.10:11434/v1",
            &trusted,
            None,
            "qwen4:32b",
            &prompt,
            &cancel,
            |_| {},
        )
        .expect_err("must block untrusted chat before connecting");
        assert!(err_chat.contains("Confirmation required"));

        // Confirm host A -> host A is allowed, host B still requires confirmation
        trusted.insert("ollama-a.example.com".to_string());
        assert!(matches!(
            check_server_endpoint_access("https://ollama-a.example.com/v1", &trusted),
            Ok(EndpointAccessCheck::Allowed(_))
        ));
        assert!(matches!(
            check_server_endpoint_access("https://ollama-b.example.com/v1", &trusted),
            Ok(EndpointAccessCheck::NeedsConfirmation(_))
        ));
        assert_eq!(
            remote_host_notice("ollama-a.example.com"),
            "Your sketch code and questions will be sent to ollama-a.example.com. Only use servers you trust."
        );
    }

    #[test]
    fn server_models_reads_reported_context_and_maps_401_403_tls_and_remote_unreachable_errors() {
        // 1. Reported context windows parsed from /v1/models
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let server = thread::spawn(move || {
            // Request 1: /v1/models with context_length and n_ctx
            let (mut s1, _) = listener.accept().expect("accept 1");
            let _ = read_http_request(&mut s1);
            let body = r#"{"object":"list","data":[{"id":"qwen4:32b","context_length":16384},{"id":"llama-ctx","meta":{"n_ctx":12288}},{"id":"plain-model"}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = s1.write_all(resp.as_bytes());

            // Request 2: HTTP 403 from Cloudflare Access
            let (mut s2, _) = listener.accept().expect("accept 2");
            let _ = read_http_request(&mut s2);
            let body403 = "Forbidden";
            let resp403 = format!(
                "HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body403.len(),
                body403
            );
            let _ = s2.write_all(resp403.as_bytes());
        });

        let endpoint = format!("http://{addr}/v1");
        let loaded = fetch_server_models(&endpoint, &HashSet::new(), None).expect("models");
        assert_eq!(loaded.models, vec!["llama-ctx", "plain-model", "qwen4:32b"]);
        assert_eq!(loaded.context_windows.get("qwen4:32b"), Some(&16_384));
        assert_eq!(loaded.context_windows.get("llama-ctx"), Some(&12_288));
        assert_eq!(loaded.context_windows.get("plain-model"), None);

        let err403 =
            fetch_server_models(&endpoint, &HashSet::new(), None).expect_err("expected 403 error");
        let mapped403 = format_coach_error(&err403, CoachEngine::External);
        assert!(
            mapped403.summary.contains("Cloudflare Access")
                && mapped403.summary.contains("allow your IP")
                && mapped403.summary.contains("service token"),
            "unexpected 403 summary: {}",
            mapped403.summary
        );
        server.join().expect("server thread");

        // 2. Error mapping for 401, TLS, and remote unreachable
        let mapped401 = format_coach_error(
            "Model server at https://ai.example.com/v1 returned HTTP 401 for /models.",
            CoachEngine::External,
        );
        assert!(mapped401.summary.contains("Cloudflare Access"));

        let mapped_tls = format_coach_error(
            "TLS error connecting to https://ai.example.com/v1: invalid peer certificate: UnknownIssuer",
            CoachEngine::External,
        );
        assert!(
            mapped_tls.summary.contains("TLS connection")
                && mapped_tls.summary.contains("certificate"),
            "unexpected TLS summary: {}",
            mapped_tls.summary
        );

        let remote_unreach = unreachable_server_message(
            "https://ai.example.com/v1",
            "dns failed: no such host",
            CoachEngine::External,
        );
        assert!(!remote_unreach.contains("ollama serve"));
        let mapped_remote = format_coach_error(&remote_unreach, CoachEngine::External);
        assert!(
            mapped_remote
                .summary
                .contains("Cannot reach the remote model server"),
            "unexpected remote unreachable summary: {}",
            mapped_remote.summary
        );
    }

    #[test]
    fn cf_access_headers_sent_only_to_configured_host_absent_when_empty_and_never_logged() {
        // Empty fields produce None
        assert!(CfAccessAuth::new("ai.example.com", "", "").is_none());
        assert!(CfAccessAuth::new("ai.example.com", "only-id", "").is_none());
        assert!(CfAccessAuth::new("ai.example.com", "", "only-secret").is_none());
        assert!(CfAccessAuth::new("ai.example.com", "bad\nid", "secret").is_none());

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let host_key = format!("127.0.0.1:{}", addr.port());

        let matching_auth = CfAccessAuth::new(&host_key, "cf-id-secret-123", "cf-secret-token-999")
            .expect("valid auth");
        let other_host_auth =
            CfAccessAuth::new("other.example.com", "cf-id-other", "cf-secret-other")
                .expect("other auth");

        // Debug output must never leak credentials
        let debug_text = format!("{matching_auth:?}");
        assert!(!debug_text.contains("cf-id-secret-123"));
        assert!(!debug_text.contains("cf-secret-token-999"));

        let server = thread::spawn(move || {
            let mut captured = Vec::new();
            for i in 0..4 {
                let (mut stream, _) = listener.accept().expect("accept");
                let req = read_http_request(&mut stream);
                captured.push(req);
                if i == 3 {
                    // 302 redirect to Cloudflare Access login must NOT be followed with CF headers
                    let resp = "HTTP/1.1 302 Found\r\nLocation: https://team.cloudflareaccess.com/cdn-cgi/access/login\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = stream.write_all(resp.as_bytes());
                } else if i == 1 {
                    let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n";
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        sse.len(),
                        sse
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else {
                    let body = r#"{"object":"list","data":[{"id":"qwen4:32b"}]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
            }
            captured
        });

        let endpoint = format!("http://{addr}/v1");
        let prompt = assemble_prompt(&CoachPromptContext {
            mode: CoachMode::Hint,
            question: "hi".to_string(),
            sketch_source: "fn draw() {}".to_string(),
            diagnostics: Vec::new(),
            focused_diagnostic: None,
            history: Vec::new(),
        });
        let cancel = AtomicBool::new(false);

        // 0: GET /v1/models with matching host -> headers present
        fetch_server_models(&endpoint, &HashSet::new(), Some(&matching_auth))
            .expect("models matching");
        // 1: POST /v1/chat/completions with matching host -> headers present
        stream_server_chat(
            &endpoint,
            &HashSet::new(),
            Some(&matching_auth),
            "qwen4:32b",
            &prompt,
            &cancel,
            |_| {},
        )
        .expect("chat matching");
        // 2: GET /v1/models with credentials bound to a DIFFERENT host -> headers absent
        fetch_server_models(&endpoint, &HashSet::new(), Some(&other_host_auth))
            .expect("models other host");
        // 3: 302 redirect to Cloudflare Access login -> stops without following, maps to CF error, never leaks secrets
        let redir_err = fetch_server_models(&endpoint, &HashSet::new(), Some(&matching_auth))
            .expect_err("redirect must error");
        assert!(!redir_err.contains("cf-id-secret-123"));
        assert!(!redir_err.contains("cf-secret-token-999"));
        assert!(format_coach_error(&redir_err, CoachEngine::External)
            .summary
            .contains("Cloudflare Access"));

        let reqs = server.join().expect("server thread");
        let req0_lower = reqs[0].to_ascii_lowercase();
        assert!(req0_lower.contains("cf-access-client-id: cf-id-secret-123"));
        assert!(req0_lower.contains("cf-access-client-secret: cf-secret-token-999"));

        let req1_lower = reqs[1].to_ascii_lowercase();
        assert!(req1_lower.contains("cf-access-client-id: cf-id-secret-123"));
        assert!(req1_lower.contains("cf-access-client-secret: cf-secret-token-999"));

        let req2_lower = reqs[2].to_ascii_lowercase();
        assert!(!req2_lower.contains("cf-access-client-id"));
        assert!(!req2_lower.contains("cf-access-client-secret"));
    }

    #[test]
    fn prompt_variants_drop_example_before_sketch_and_isolate_no_error_rules() {
        let small_sketch = "use hipparchia::prelude::*;\n\nfn draw() {\n    background(0);\n    circle(64, 64, 40);\n}\n\nsketch!(fn draw);\n";
        let diag = sample_rect_e0308();

        // Error modes must NOT include "do not invent bugs" / "nothing to fix" mixed signal.
        for mode in CoachMode::ALL {
            let err_prompt = assemble_prompt_with_budget(
                &CoachPromptContext {
                    mode,
                    question: String::new(),
                    sketch_source: small_sketch.to_string(),
                    diagnostics: vec![diag.clone()],
                    focused_diagnostic: Some(diag.clone()),
                    history: Vec::new(),
                },
                4096,
            );
            assert!(err_prompt.system_prompt.contains(COACH_SHARED_INTRO));
            assert!(
                err_prompt.example_included,
                "4K context should fit example for small sketch in {mode:?}"
            );
            assert!(!err_prompt.sketch_trimmed);
            assert!(err_prompt.estimated_tokens <= err_prompt.prompt_budget);
            assert!(
                !err_prompt
                    .system_prompt
                    .to_ascii_lowercase()
                    .contains("nothing to fix"),
                "error mode {mode:?} must not contain no-error 'nothing to fix' text"
            );
            assert!(
                err_prompt
                    .user_prompt
                    .contains("There is an error on line 6."),
                "task line should state error line cleanly, got: {}",
                err_prompt.user_prompt
            );
        }

        // Clean no-error CODE & HINT variants state clean behavior explicitly.
        let clean_code = assemble_prompt(&CoachPromptContext {
            mode: CoachMode::Code,
            question: String::new(),
            sketch_source: small_sketch.to_string(),
            diagnostics: Vec::new(),
            focused_diagnostic: None,
            history: Vec::new(),
        });
        assert!(clean_code
            .system_prompt
            .contains("Nothing to fix - the sketch compiles and runs."));
        assert!(clean_code
            .user_prompt
            .contains("The sketch compiles and runs with no errors."));

        let clean_hint = assemble_prompt(&CoachPromptContext {
            mode: CoachMode::Hint,
            question: String::new(),
            sketch_source: small_sketch.to_string(),
            diagnostics: Vec::new(),
            focused_diagnostic: None,
            history: Vec::new(),
        });
        assert!(clean_hint
            .system_prompt
            .contains("Say that it works in one sentence"));
        assert!(clean_hint.system_prompt.contains("experiment, not a fix"));

        // Tight 4K budget drops the example BEFORE trimming or dropping the sketch.
        let mut large_sketch = String::from("use hipparchia::prelude::*;\nfn draw() {\n");
        for i in 0..112 {
            large_sketch.push_str(&format!("    circle({i}.0, 64.0, 12.0); // marker_{i}\n"));
        }
        large_sketch.push_str("}\nsketch!(fn draw);\n");
        let full = assemble_prompt_with_budget(
            &CoachPromptContext {
                mode: CoachMode::Explain,
                question: String::new(),
                sketch_source: large_sketch.clone(),
                diagnostics: Vec::new(),
                focused_diagnostic: None,
                history: Vec::new(),
            },
            8192,
        );
        assert!(full.example_included);
        assert!(!full.sketch_trimmed);

        let tight = assemble_prompt_with_budget(
            &CoachPromptContext {
                mode: CoachMode::Explain,
                question: String::new(),
                sketch_source: large_sketch,
                diagnostics: Vec::new(),
                focused_diagnostic: None,
                history: Vec::new(),
            },
            4096,
        );
        assert!(
            !tight.example_included,
            "tight 4K budget must drop the example before trimming the sketch"
        );
        assert!(
            !tight.sketch_trimmed,
            "sketch should remain untrimmed when dropping the example frees enough room"
        );
        assert!(tight.user_prompt.contains("marker_0"));
        assert!(tight.user_prompt.contains("marker_111"));
        assert!(tight.estimated_tokens <= tight.prompt_budget);
    }

    #[test]
    fn enhanced_code_splicer_handles_macro_append_signature_multiline_and_matching_lines() {
        // 1. Standalone sketch!(fn draw); append
        let no_macro =
            "use hipparchia::prelude::*;\n\nfn draw() {\n    circle(64.0, 64.0, 40.0);\n}\n";
        let cands = build_code_fix_candidates(
            "Add sketch macro:\n```rust\nsketch!(fn draw);\n```",
            Some(&CodeSpliceContext {
                original_source: no_macro,
                error_line: Some(5),
            }),
        );
        assert!(cands
            .iter()
            .any(|c| c.contains("fn draw()") && c.contains("sketch!(fn draw);")));

        // 2. Single-line signature replacement `fn draw(&mut self) {`
        let imm_self = "use hipparchia::prelude::*;\nstruct S { x: f32 }\nimpl Sketch for S {\n    fn draw(&self) {\n        self.x += 1.0;\n    }\n}\nsketch!(S);\n";
        let sig_cands = build_code_fix_candidates(
            "Make draw mutable:\n```rust\n    fn draw(&mut self) {\n```",
            Some(&CodeSpliceContext {
                original_source: imm_self,
                error_line: Some(4),
            }),
        );
        assert!(sig_cands
            .iter()
            .any(|c| c.contains("    fn draw(&mut self) {") && c.contains("self.x += 1.0;")));

        // 3. Matching-line splice when error is reported inside loop body
        let iter_src =
            "fn draw(&mut self) {\n    for b in &self.balls {\n        b.x += 1.0;\n    }\n}\n";
        let iter_cands = build_code_fix_candidates(
            "Iterate mutably:\n```rust\nfor b in self.balls.iter_mut() {\n```",
            Some(&CodeSpliceContext {
                original_source: iter_src,
                error_line: Some(3),
            }),
        );
        assert!(iter_cands.iter().any(
            |c| c.contains("    for b in self.balls.iter_mut() {") && c.contains("b.x += 1.0;")
        ));

        // 4. Numbered-line snippet on clean sketch (error_line = None)
        let rot_src =
            "fn draw() {\n    let angle = frame_count() as f32 * 0.05;\n    rotate(angle);\n}\n";
        let num_cands = build_code_fix_candidates(
            "Increase speed:\n```rust\n  2 |     let angle = frame_count() as f32 * 2.0;\n```",
            Some(&CodeSpliceContext {
                original_source: rot_src,
                error_line: None,
            }),
        );
        assert!(num_cands.iter().any(|c| c
            .contains("    let angle = frame_count() as f32 * 2.0;")
            && c.contains("rotate(angle);")));
    }

    #[test]
    fn streaming_repeat_guard_and_code_first_fence_stop_prevent_loops() {
        // 1. Exact numbered-list + code-block loop reported on Qwen3.5 4B
        let numbered_loop = concat!(
            "1. Line 66: `self.drops` is not initialized in `setup()`. You need to populate it.\n",
            "```rust\n",
            "fn setup(&mut self) {\n    self.drops = vec![];\n}\n",
            "```\n",
            "2. Line 66: `self.drops` is not initialized in `setup()`. You need to populate it.\n",
            "```rust\n",
            "fn setup(&mut self) {\n    self.drops = vec![];\n}\n",
            "```\n"
        );
        let cut = detect_streaming_repeat(numbered_loop).expect("must catch numbered repeat loop");
        let kept = &numbered_loop[..cut];
        assert!(kept.contains("1. Line 66:"));
        assert!(kept.contains("fn setup(&mut self)"));
        assert!(!kept.contains("2. Line 66:"));

        // 2. Repeated code block with different prose lead-in
        let code_loop = concat!(
            "First attempt:\n```rust\nfn setup(&mut self) {\n    size(128, 128);\n    self.drops = vec![];\n}\n```\n\n",
            "Second attempt:\n```rust\nfn setup(&mut self) {\n    size(128, 128);\n    self.drops = vec![];\n}\n```\n"
        );
        let cut2 = detect_streaming_repeat(code_loop).expect("must catch repeated code block");
        assert!(!code_loop[..cut2].contains("Second attempt:\n```rust"));

        // 3. Intra-paragraph repeated sentence loop (no newlines between repeats)
        let para_loop = "Since `draw_band` takes `&mut self`, and the loop borrows `self` immutably, you cannot call it directly. Try iterating by index instead. Since `draw_band` takes `&mut self`, and the loop borrows `self` immutably, you cannot call it directly.";
        let cut3 = detect_streaming_repeat(para_loop).expect("must catch intra-paragraph loop");
        assert_eq!(
            &para_loop[..cut3],
            "Since `draw_band` takes `&mut self`, and the loop borrows `self` immutably, you cannot call it directly. Try iterating by index instead."
        );

        // 4. Normal distinct prose + single code block must NOT trigger repeat guard
        let normal = "Changed `40` to `40.0`, because `circle()` expects decimal numbers (`f32`).\n```rust\ncircle(64.0, 64.0, 40.0);\n```\n";
        assert_eq!(detect_streaming_repeat(normal), None);

        // 5. CODE first-closed-fence stop cuts immediately after the first closing fence
        let code_extra = "Changed `40` to `40.0`.\n```rust\ncircle(64.0, 64.0, 40.0);\n```\nExtra trailing paragraph that must be dropped.\n```rust\ncircle(64.0, 64.0, 40.0);\n```\n";
        let end = find_first_closed_code_block_end(code_extra, false)
            .expect("must detect closing fence of first code block");
        let kept_code = &code_extra[..end];
        assert!(kept_code.ends_with("```"));
        assert!(!kept_code.contains("Extra trailing paragraph"));

        // 6. End-to-end SSE test: sends frequency_penalty, stops CODE stream on first closed fence,
        // and stops HINT stream when a paragraph repeats.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let server = thread::spawn(move || {
            let mut captured = Vec::new();
            for idx in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept");
                captured.push(read_http_request(&mut stream));
                let sse = if idx == 0 {
                    concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Changed `40` to `40.0`.\\n```rust\\ncircle(64.0, 64.0, 40.0);\\n```\\n\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"2. Repeated block should never appear\"}}]}\n\n",
                        "data: [DONE]\n\n"
                    )
                } else {
                    concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"1. Check line 6: `circle()` expects decimal numbers (`f32`) like `40.0`.\\n\\n\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"2. Check line 6: `circle()` expects decimal numbers (`f32`) like `40.0`.\\n\\n\"}}]}\n\n",
                        "data: [DONE]\n\n"
                    )
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse.len(),
                    sse
                );
                let _ = stream.write_all(resp.as_bytes());
            }
            captured
        });

        let endpoint = format!("http://{addr}/v1");
        let cancel = AtomicBool::new(false);

        let code_prompt = assemble_prompt(&CoachPromptContext {
            mode: CoachMode::Code,
            question: String::new(),
            sketch_source: "fn draw() { circle(64, 64, 40); }".to_string(),
            diagnostics: vec![sample_rect_e0308()],
            focused_diagnostic: None,
            history: Vec::new(),
        });
        let code_reply = stream_local_chat(&endpoint, "qwen3.5-4b", &code_prompt, &cancel, |_| {})
            .expect("code stream");
        assert!(code_reply.ends_with("```"));
        assert!(!code_reply.contains("2. Repeated block"));

        let hint_prompt = assemble_prompt(&CoachPromptContext {
            mode: CoachMode::Hint,
            question: String::new(),
            sketch_source: "fn draw() { circle(64, 64, 40); }".to_string(),
            diagnostics: vec![sample_rect_e0308()],
            focused_diagnostic: None,
            history: Vec::new(),
        });
        let hint_reply = stream_local_chat(&endpoint, "qwen3.5-4b", &hint_prompt, &cancel, |_| {})
            .expect("hint stream");
        assert!(hint_reply.contains("1. Check line 6:"));
        assert!(!hint_reply.contains("2. Check line 6:"));

        let reqs = server.join().expect("server thread");
        assert!(
            reqs[0].contains("\"frequency_penalty\":0.05"),
            "expected frequency_penalty in request, got: {}",
            reqs[0]
        );
    }

    #[test]
    fn engine_aware_error_mapping_covers_builtin_crash_timeout_external_and_remote() {
        // 1. Built-in crashed (e.g. OOM SIGKILL) -> plain built-in message + exit status & stderr in details,
        //    never tells the user to start Ollama / LM Studio / llama-server.
        let report = SidecarExitReport {
            status_summary: "signal 9 (SIGKILL)".to_string(),
            stderr_tail: "ggml_backend_alloc: out of memory".to_string(),
        };
        let raw_crash =
            format_builtin_sidecar_exit_error(&report, Some("connection reset by peer"));
        let mapped_crash = format_coach_error(&raw_crash, CoachEngine::BuiltIn);
        let summary_lower = mapped_crash.summary.to_ascii_lowercase();
        assert!(
            summary_lower.contains("built-in engine stopped unexpectedly"),
            "got: {}",
            mapped_crash.summary
        );
        assert!(summary_lower.contains("out of memory"));
        assert!(summary_lower.contains("graphics driver"));
        assert!(mapped_crash.summary.contains("[RETRY ENGINE]"));
        assert!(!summary_lower.contains("ollama"));
        assert!(!summary_lower.contains("lm studio"));
        assert!(!summary_lower.contains("llama-server"));
        let details = mapped_crash.details.as_deref().unwrap_or("");
        assert!(details.contains("signal 9 (SIGKILL)"), "details: {details}");
        assert!(
            details.contains("ggml_backend_alloc: out of memory"),
            "details: {details}"
        );

        // 2. Built-in timeout -> suggests smaller model / shorter question, never Ollama.
        let raw_timeout_stream = "Stream interrupted: timed out waiting for next token";
        let mapped_timeout = format_coach_error(raw_timeout_stream, CoachEngine::BuiltIn);
        let timeout_lower = mapped_timeout.summary.to_ascii_lowercase();
        assert!(
            timeout_lower.contains("took too long"),
            "got: {}",
            mapped_timeout.summary
        );
        assert!(timeout_lower.contains("smaller model"));
        assert!(timeout_lower.contains("shorter question"));
        assert!(!timeout_lower.contains("ollama"));
        assert!(!timeout_lower.contains("lm studio"));

        let raw_builtin_unreach = unreachable_server_message(
            "http://127.0.0.1:45678/v1",
            "timeout: per read",
            CoachEngine::BuiltIn,
        );
        assert!(!raw_builtin_unreach.to_ascii_lowercase().contains("ollama"));
        let mapped_builtin_timeout = format_coach_error(&raw_builtin_unreach, CoachEngine::BuiltIn);
        assert!(mapped_builtin_timeout
            .summary
            .to_ascii_lowercase()
            .contains("took too long"));

        // Even a connection-refused or legacy "no local model server reachable" string on BuiltIn
        // must never tell the user to start Ollama.
        for raw in [
            unreachable_server_message(
                "http://127.0.0.1:45678/v1",
                "connection refused",
                CoachEngine::BuiltIn,
            ),
            "No local model server reachable at http://127.0.0.1:45678/v1 (connection refused)."
                .to_string(),
        ] {
            let mapped = format_coach_error(&raw, CoachEngine::BuiltIn);
            let low = mapped.summary.to_ascii_lowercase();
            assert!(!low.contains("ollama"), "leaked ollama: {}", mapped.summary);
            assert!(
                !low.contains("lm studio"),
                "leaked lm studio: {}",
                mapped.summary
            );
            assert!(
                mapped.summary.contains("[RETRY ENGINE]"),
                "got: {}",
                mapped.summary
            );
        }

        // 3. External local server down -> preserves existing Ollama / LM Studio / llama-server message.
        let ext_local = unreachable_server_message(
            "http://localhost:11434/v1",
            "connection refused",
            CoachEngine::External,
        );
        let mapped_ext_local = format_coach_error(&ext_local, CoachEngine::External);
        assert_eq!(
            mapped_ext_local.summary,
            "Cannot reach the local model server. Start Ollama, LM Studio, or llama-server, then click [RETRY]."
        );

        // 4. External remote server down -> preserves remote server message.
        let ext_remote = unreachable_server_message(
            "https://coach.example.com/v1",
            "connection refused",
            CoachEngine::External,
        );
        let mapped_ext_remote = format_coach_error(&ext_remote, CoachEngine::External);
        assert_eq!(
            mapped_ext_remote.summary,
            "Cannot reach the remote model server. Check the URL, that the server is running, and your network connection, then click [RETRY]."
        );
    }

    #[test]
    fn chat_stream_timeout_configuration_avoids_global_cap_and_allows_slow_prefill() {
        let cfg = chat_stream_agent_config(true);
        let timeouts = cfg.timeouts();
        assert_eq!(
            timeouts.global, None,
            "chat stream must not enforce a 120s global timeout"
        );
        assert_eq!(
            timeouts.recv_body, None,
            "chat stream must not enforce a total body duration cap while tokens stream"
        );
        assert_eq!(timeouts.connect, Some(CHAT_CONNECT_TIMEOUT));
        assert!(CHAT_CONNECT_TIMEOUT <= Duration::from_secs(10));
        assert_eq!(timeouts.recv_response, Some(CHAT_FIRST_TOKEN_TIMEOUT));
        assert!(CHAT_FIRST_TOKEN_TIMEOUT >= Duration::from_secs(300));
        assert_eq!(cfg.timeout_per_read(), Some(CHAT_PER_READ_TIMEOUT));
        assert!(CHAT_PER_READ_TIMEOUT >= Duration::from_secs(300));

        let no_redir = chat_stream_agent_config(false);
        assert_eq!(no_redir.max_redirects(), 0);
        assert_eq!(no_redir.timeouts().global, None);
    }

    #[test]
    fn coach_retrieval_and_api_card_cover_multi_stage_shaders_buffers_and_textures() {
        assert!(COACH_API_CARD.contains("RenderShader"));
        assert!(COACH_API_CARD.contains("ComputeShader"));
        assert!(COACH_API_CARD.contains("draw_quads"));
        assert!(COACH_API_CARD.contains("clear_depth"));
        assert!(COACH_API_CARD.contains("canvas_to_texture"));
        assert!(COACH_API_CARD.contains("texture_to_canvas"));
        assert!(COACH_API_CARD.contains("write_<name>"));

        let render_hits = retrieve_reference_docs(
            "how do I draw 3D triangles with RenderShader Varyings and clear_depth",
            3,
        );
        assert!(
            render_hits.iter().any(|d| d.slug == "render_shader"),
            "expected render_shader doc, got: {:?}",
            render_hits.iter().map(|d| d.slug).collect::<Vec<_>>()
        );

        let compute_hits = retrieve_reference_docs(
            "how do I update a Buffer in a ComputeShader with dispatch",
            3,
        );
        assert!(
            compute_hits.iter().any(|d| d.slug == "compute_shader"),
            "expected compute_shader doc, got: {:?}",
            compute_hits.iter().map(|d| d.slug).collect::<Vec<_>>()
        );
        assert!(
            compute_hits.iter().any(|d| d.slug == "buffer"),
            "expected buffer doc, got: {:?}",
            compute_hits.iter().map(|d| d.slug).collect::<Vec<_>>()
        );

        let tex_hits = retrieve_reference_docs(
            "how do I copy canvas_to_texture and sample with tex_sample",
            3,
        );
        assert!(
            tex_hits
                .iter()
                .any(|d| d.slug == "texture" || d.slug == "canvas_to_texture"),
            "expected texture/canvas_to_texture doc, got: {:?}",
            tex_hits.iter().map(|d| d.slug).collect::<Vec<_>>()
        );
    }
}
