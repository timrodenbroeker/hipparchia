//! Desktop-only CLI Agent Coach backend (`CoachEngine::CliAgent`).
//!
//! Runs the user's own unmodified CLI coding agent (`claude`, `opencode`, or `vibe`)
//! in read-only mode (tools disabled, empty scratch working directory) on a background
//! `std::thread`, streaming text deltas into the existing Coach UI and killing the full
//! child process tree via [`crate::process_guard::ManagedChild`] on cancel, timeout, or exit.
//! In agent edit mode ([`CliTurnRequest::agent`]), Claude Code and OpenCode run with every
//! built-in tool disabled and Hipparchia's per-turn MCP server ([`crate::coach_agent`]) as
//! their only tools.

use crate::coach::{apply_stream_guard_chunk, AssembledPrompt, CoachMode};
use crate::coach_agent::{AGENT_TOOL_NAMES, MCP_SERVER_NAME};
use crate::process_guard::{ManagedChild, DEFAULT_TERMINATE_GRACE};
use crate::settings::CliAgentTool;
use crate::toolchain::new_hidden_command;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(unix)]
use std::sync::OnceLock;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Context window budget for CLI Agent Coach turns (larger than local 8K models so
/// sketches, diagnostics, API card, and retrieved docs fit without premature trimming).
pub const CLI_COACH_CONTEXT_WINDOW: usize = 32_768;

/// Default maximum wait for the first stdout event or handshake line from a CLI agent.
pub const DEFAULT_CLI_STARTUP_TIMEOUT: Duration = Duration::from_secs(45);
/// Default maximum idle silence between streamed events from a CLI agent.
pub const DEFAULT_CLI_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
/// Default hard wall-clock ceiling for a single CLI Coach turn.
pub const DEFAULT_CLI_OVERALL_TIMEOUT: Duration = Duration::from_secs(300);
/// Default timeout for lightweight preflight checks (`--version`, `auth status`, `models`).
pub const DEFAULT_CLI_PROBE_TIMEOUT: Duration = Duration::from_secs(6);
/// Timeouts for agent edit turns: tool calls (especially compiles) leave longer gaps
/// between streamed events, and a turn may compile several candidates.
pub const AGENT_CLI_TIMEOUTS: CliTimeouts = CliTimeouts {
    startup: DEFAULT_CLI_STARTUP_TIMEOUT,
    idle: Duration::from_secs(240),
    overall: Duration::from_secs(600),
};
/// Timeout for the one-time cached login-shell `PATH` probe on macOS/Linux.
#[cfg(unix)]
const LOGIN_SHELL_PATH_TIMEOUT: Duration = Duration::from_millis(1500);
/// Maximum lines kept in the per-process stderr ring buffer.
const MAX_STDERR_LINES: usize = 40;
/// Maximum grace wait when cancelling/timing out a CLI child process tree.
const CLI_CANCEL_GRACE: Duration = Duration::from_millis(400);

/// Timeout configuration for a single CLI Coach turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CliTimeouts {
    pub startup: Duration,
    pub idle: Duration,
    pub overall: Duration,
}

impl Default for CliTimeouts {
    fn default() -> Self {
        Self {
            startup: DEFAULT_CLI_STARTUP_TIMEOUT,
            idle: DEFAULT_CLI_IDLE_TIMEOUT,
            overall: DEFAULT_CLI_OVERALL_TIMEOUT,
        }
    }
}

/// Phase during which a CLI invocation timed out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliTimeoutPhase {
    Startup,
    Idle,
    Overall,
}

impl CliTimeoutPhase {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Startup => "waiting for first response",
            Self::Idle => "waiting for next output chunk",
            Self::Overall => "exceeded maximum turn duration",
        }
    }
}

/// Structured error returned by CLI agent adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliAgentError {
    OptInRequired,
    NotInstalled {
        tool: CliAgentTool,
        detail: String,
    },
    NotLoggedIn {
        tool: CliAgentTool,
        command_hint: String,
        detail: String,
    },
    RateLimited {
        tool: CliAgentTool,
        detail: String,
    },
    Timeout {
        tool: CliAgentTool,
        phase: CliTimeoutPhase,
        detail: String,
    },
    Cancelled,
    ProcessFailed {
        tool: CliAgentTool,
        exit_summary: String,
        stderr_tail: String,
        detail: String,
    },
    ProtocolError {
        tool: CliAgentTool,
        detail: String,
    },
}

impl fmt::Display for CliAgentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OptInRequired => write!(
                f,
                "CLI Agent opt-in required: confirm the cloud/external CLI notice before sending a request."
            ),
            Self::NotInstalled { tool, detail } => {
                write!(
                    f,
                    "{} binary was not found on this computer ({detail}). Install it or click [BROWSE] in [CFG].",
                    tool.display_name()
                )
            }
            Self::NotLoggedIn {
                tool,
                command_hint,
                detail,
            } => {
                if detail.is_empty() {
                    write!(
                        f,
                        "{} is not signed in. {command_hint}",
                        tool.display_name()
                    )
                } else {
                    write!(
                        f,
                        "{} is not signed in. {command_hint}\nDetails: {detail}",
                        tool.display_name()
                    )
                }
            }
            Self::RateLimited { tool, detail } => {
                if detail.is_empty() {
                    write!(
                        f,
                        "{} reached a rate or usage limit. Wait a moment or switch models.",
                        tool.display_name()
                    )
                } else {
                    write!(
                        f,
                        "{} reached a rate or usage limit.\nDetails: {detail}",
                        tool.display_name()
                    )
                }
            }
            Self::Timeout {
                tool,
                phase,
                detail,
            } => {
                if detail.is_empty() {
                    write!(
                        f,
                        "{} timed out while {}.",
                        tool.display_name(),
                        phase.as_str()
                    )
                } else {
                    write!(
                        f,
                        "{} timed out while {}.\nDetails: {detail}",
                        tool.display_name(),
                        phase.as_str()
                    )
                }
            }
            Self::Cancelled => write!(f, "CLI request cancelled."),
            Self::ProcessFailed {
                tool,
                exit_summary,
                stderr_tail,
                detail,
            } => {
                write!(f, "{} failed ({exit_summary}).", tool.display_name())?;
                if !detail.is_empty() {
                    write!(f, "\nError: {detail}")?;
                }
                if !stderr_tail.is_empty() {
                    write!(f, "\nRecent stderr:\n{stderr_tail}")?;
                }
                Ok(())
            }
            Self::ProtocolError { tool, detail } => {
                write!(
                    f,
                    "{} returned an unexpected response format.\nDetails: {detail}",
                    tool.display_name()
                )
            }
        }
    }
}

impl std::error::Error for CliAgentError {}

// ---------------------------------------------------------------------------
// Opt-in copy & tool metadata
// ---------------------------------------------------------------------------

/// Structured cloud/external opt-in notice rendered before the first CLI request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliOptInNotice {
    pub title: String,
    pub intro: String,
    pub bullets: Vec<String>,
    pub untested_note: Option<&'static str>,
}

/// Returns `true` when an OpenCode model identifier appears to be an OpenCode Zen
/// free-tier model (which retains data per OpenCode Zen documentation).
pub fn is_opencode_free_model(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    lower.ends_with("-free")
        || lower.contains("/free")
        || lower == "opencode/big-pickle"
        || lower.starts_with("opencode/minimax-") && lower.ends_with("free")
}

/// Returns a short install / setup hint for the given CLI tool.
pub const fn cli_install_hint(tool: CliAgentTool) -> &'static str {
    match tool {
        CliAgentTool::Claude => "Install Claude Code from code.claude.com or click [BROWSE].",
        CliAgentTool::OpenCode => "Install OpenCode from opencode.ai or click [BROWSE].",
        CliAgentTool::MistralVibe => {
            "Install Mistral Vibe (`vibe`) from docs.mistral.ai or click [BROWSE]."
        }
    }
}

/// Returns the terminal sign-in command hint for the given CLI tool.
pub const fn cli_login_hint(tool: CliAgentTool) -> &'static str {
    match tool {
        CliAgentTool::Claude => "Run `claude auth login` in your terminal, then click [RETRY].",
        CliAgentTool::OpenCode => {
            "Run `opencode auth login` (or configure a provider in ~/.config/opencode), then click [RETRY]."
        }
        CliAgentTool::MistralVibe => {
            "Run `vibe --setup` or set MISTRAL_API_KEY, then click [RETRY]."
        }
    }
}

/// Returns concise UI help text for the selected CLI tool in `[CFG]`.
pub const fn cli_tool_help_note(tool: CliAgentTool) -> &'static str {
    match tool {
        CliAgentTool::Claude => {
            "Uses `claude -p` (stream-json) with tools disabled. Suggested models: leave blank for default, or sonnet / haiku / opus."
        }
        CliAgentTool::OpenCode => {
            "Uses `opencode acp` with tools denied. Data stays local for ollama/* models; cloud/Zen providers follow their own retention policies."
        }
        CliAgentTool::MistralVibe => {
            "Uses `vibe -p --output streaming --disabled-tools \"*\"` (untested against the real tool). Configure credentials with `vibe --setup` or MISTRAL_API_KEY."
        }
    }
}

/// Builds the explicit one-time opt-in notice tailored accurately to `tool` and `model`.
/// Opt-in bullet describing the optional `[AGENT]` edit mode (Claude Code and OpenCode).
pub const AGENT_MODE_OPT_IN_BULLET: &str = "Optional agent mode ([AGENT], off by default): [CODE] requests may change your sketch, but the agent can only use Hipparchia's own tools (read the sketch, list problems, look up docs, compile a candidate, propose an edit). It has no shell, no file access and no web tools of its own. Your sketch source is sent to the provider like in chat, and nothing changes until you review the diff and click [APPLY].";

pub fn cli_cloud_opt_in_notice(tool: CliAgentTool, model: Option<&str>) -> CliOptInNotice {
    let model_clean = model.map(str::trim).filter(|m| !m.is_empty());
    match tool {
        CliAgentTool::Claude => CliOptInNotice {
            title: "Use installed CLI Agent: Claude Code (Cloud)".to_string(),
            intro: "Unlike the built-in local Coach, this engine runs the unmodified `claude` binary already installed on your computer using your own Claude account or API key.".to_string(),
            bullets: vec![
                "What is sent: your current sketch code, compiler/shader errors, your questions, and Hipparchia reference snippets are sent to Anthropic servers (or your configured Bedrock/Vertex/Foundry endpoint).".to_string(),
                "Your account & billing: usage counts against your own Claude subscription limits or API billing and is governed by Anthropic's terms and privacy policy. Hipparchia never reads or stores your login tokens.".to_string(),
                "Read-only Coach: file, web, and terminal tools are disabled in this mode; suggested fixes still go through Hipparchia's compiler before [APPLY].".to_string(),
                AGENT_MODE_OPT_IN_BULLET.to_string(),
            ],
            untested_note: None,
        },
        CliAgentTool::OpenCode => {
            let where_it_goes = if let Some(m) = model_clean {
                if m.to_ascii_lowercase().starts_with("ollama/")
                    || m.to_ascii_lowercase().starts_with("ollama-local/")
                {
                    format!(
                        "Where it goes: `{m}` targets a local Ollama provider configured in OpenCode, so requests stay on your machine unless you switch to a cloud model."
                    )
                } else if is_opencode_free_model(m) {
                    format!(
                        "Where it goes: `{m}` uses OpenCode Zen free-tier routing (OpenCode's docs state free Zen models retain data; paid Zen models state no retention, and ollama/* stays local)."
                    )
                } else {
                    format!(
                        "Where it goes: depends on OpenCode's provider for `{m}` (ollama/* stays local; BYO API keys go to that provider; OpenCode Zen free models retain data)."
                    )
                }
            } else {
                "Where it goes: depends on OpenCode's configured provider — local Ollama models stay on this machine, BYO API providers send data to that provider, and OpenCode Zen free models retain data (paid Zen states no retention).".to_string()
            };
            CliOptInNotice {
                title: "Use installed CLI Agent: OpenCode (External / Cloud)".to_string(),
                intro: "This engine runs the unmodified `opencode` binary already installed on your computer via its editor protocol (`opencode acp`) using your own OpenCode configuration.".to_string(),
                bullets: vec![
                    format!("What is sent: your current sketch code, compiler/shader errors, your questions, and Hipparchia reference snippets. {where_it_goes}"),
                    "Your account & billing: any cloud provider usage counts against your own provider limits or API billing under that provider's terms. Hipparchia never reads or stores your credentials.".to_string(),
                    "Read-only Coach: OpenCode's file, shell, and web tools are denied in this mode; suggested fixes still go through Hipparchia's compiler before [APPLY].".to_string(),
                    AGENT_MODE_OPT_IN_BULLET.to_string(),
                ],
                untested_note: None,
            }
        }
        CliAgentTool::MistralVibe => CliOptInNotice {
            title: "Use installed CLI Agent: Mistral Vibe (Cloud / External)".to_string(),
            intro: "This engine runs the unmodified `vibe` binary already installed on your computer using your own Mistral API key or `~/.vibe/config.toml` provider.".to_string(),
            bullets: vec![
                "What is sent: your current sketch code, compiler/shader errors, your questions, and Hipparchia reference snippets are sent to Mistral AI servers (EU-hosted by default; free/consumer tiers may use data for training unless opted out in Mistral settings, and standard API requests are retained for 30 days) or a local model configured in `~/.vibe/config.toml`.".to_string(),
                "Your account & billing: usage counts against your own Mistral account or API billing under Mistral's terms and privacy policy. Hipparchia never reads or stores your API keys.".to_string(),
                "Read-only Coach: all Vibe tools are disabled (`--disabled-tools \"*\"`, no `--auto-approve`); suggested fixes still go through Hipparchia's compiler before [APPLY].".to_string(),
                "Agent mode is not available for Mistral Vibe: it stays chat-only, because Hipparchia cannot limit it to Hipparchia's own tools without changing your Vibe configuration.".to_string(),
            ],
            untested_note: Some(
                "Note: Mistral Vibe integration was built from Mistral's official CLI documentation and is untested against the real `vibe` binary.",
            ),
        },
    }
}

// ---------------------------------------------------------------------------
// Cross-platform binary discovery + cached login-shell PATH
// ---------------------------------------------------------------------------

/// Where a CLI binary was located during discovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliDiscoverySource {
    ExplicitOverride,
    EnvPath,
    KnownInstallDir,
    LoginShellPath,
}

/// Discovered CLI binary path and how it was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliBinaryLocation {
    pub path: PathBuf,
    pub source: CliDiscoverySource,
}

/// Injectable environment inputs for deterministic cross-platform discovery tests.
#[derive(Debug, Clone)]
pub struct DiscoveryEnv {
    pub explicit_override: Option<PathBuf>,
    pub env_path: Option<OsString>,
    pub login_shell_path: Option<OsString>,
    pub home_dir: Option<PathBuf>,
    pub local_app_data: Option<PathBuf>,
    pub app_data: Option<PathBuf>,
    pub is_windows: bool,
    pub is_macos: bool,
    pub is_linux: bool,
}

impl DiscoveryEnv {
    /// Captures the current host's discovery environment (including cached login-shell `PATH`
    /// on macOS/Linux).
    pub fn host(explicit_override: Option<PathBuf>) -> Self {
        Self {
            explicit_override,
            env_path: std::env::var_os("PATH"),
            login_shell_path: cached_login_shell_path().map(OsString::from),
            home_dir: dirs::home_dir(),
            local_app_data: std::env::var_os("LOCALAPPDATA")
                .map(PathBuf::from)
                .or_else(dirs::data_local_dir),
            app_data: std::env::var_os("APPDATA")
                .map(PathBuf::from)
                .or_else(dirs::config_dir),
            is_windows: cfg!(windows),
            is_macos: cfg!(target_os = "macos"),
            is_linux: cfg!(target_os = "linux"),
        }
    }
}

/// Probes the user's login shell once on macOS/Linux to recover shell-profile `PATH`
/// entries missing from Finder/Dock/desktop-launcher GUI environments.
pub fn cached_login_shell_path() -> Option<&'static str> {
    #[cfg(unix)]
    {
        static CACHED: OnceLock<Option<String>> = OnceLock::new();
        CACHED.get_or_init(probe_login_shell_path).as_deref()
    }
    #[cfg(not(unix))]
    {
        None
    }
}

#[cfg(unix)]
fn probe_login_shell_path() -> Option<String> {
    let shell = std::env::var("SHELL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && Path::new(s).is_file())
        .unwrap_or_else(|| {
            if cfg!(target_os = "macos") && Path::new("/bin/zsh").is_file() {
                "/bin/zsh".to_string()
            } else {
                "/bin/sh".to_string()
            }
        });

    let mut cmd = new_hidden_command(&shell);
    cmd.args(["-lc", "printf '%s' \"$PATH\""])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .env("TERM", "dumb");

    let mut child = ManagedChild::spawn(&mut cmd).ok()?;
    let stdout = child.take_stdout()?;
    let reader_handle = thread::Builder::new()
        .name("hipparchia-cli-shell-path".into())
        .spawn(move || {
            let mut out = String::new();
            let mut r = BufReader::new(stdout);
            let _ = std::io::Read::read_to_string(&mut r, &mut out);
            out
        })
        .ok()?;

    let deadline = Instant::now() + LOGIN_SHELL_PATH_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let raw = reader_handle.join().unwrap_or_default();
                let trimmed = raw.trim();
                if status.success() && !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
                return None;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    child.terminate(Duration::from_millis(150));
                    let _ = reader_handle.join();
                    return None;
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                child.terminate(Duration::from_millis(150));
                let _ = reader_handle.join();
                return None;
            }
        }
    }
}

/// Discovers `tool` using the current host environment and an optional explicit path override.
pub fn discover_cli_binary(
    tool: CliAgentTool,
    explicit_override: Option<&Path>,
) -> Option<CliBinaryLocation> {
    let env = DiscoveryEnv::host(explicit_override.map(Path::to_path_buf));
    discover_cli_binary_with_env(tool, &env)
}

/// Discovers `tool` deterministically in priority order:
/// 1. Explicit path override (`ai_cli_path` / `[BROWSE]`)
/// 2. Current process `PATH`
/// 3. Well-known OS/user install directories
/// 4. Cached login-shell `PATH` (macOS/Linux)
pub fn discover_cli_binary_with_env(
    tool: CliAgentTool,
    env: &DiscoveryEnv,
) -> Option<CliBinaryLocation> {
    let bin_name = tool.binary_name();

    // 1. Explicit override
    if let Some(override_path) = env
        .explicit_override
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty())
    {
        if let Some(found) = resolve_explicit_path(override_path, env.is_windows) {
            return Some(CliBinaryLocation {
                path: found,
                source: CliDiscoverySource::ExplicitOverride,
            });
        }
    }

    // 2. Process PATH
    if let Some(env_path) = env.env_path.as_deref() {
        for dir in split_search_paths(env_path, env.is_windows) {
            if let Some(found) = resolve_in_dir(&dir, bin_name, env.is_windows) {
                return Some(CliBinaryLocation {
                    path: found,
                    source: CliDiscoverySource::EnvPath,
                });
            }
        }
    }

    // 3. Curated common user/system install directories
    for dir in known_install_dirs(env) {
        if let Some(found) = resolve_in_dir(&dir, bin_name, env.is_windows) {
            return Some(CliBinaryLocation {
                path: found,
                source: CliDiscoverySource::KnownInstallDir,
            });
        }
    }

    // 4. Cached login-shell PATH (macOS/Linux)
    if !env.is_windows {
        if let Some(shell_path) = env.login_shell_path.as_deref() {
            for dir in split_search_paths(shell_path, false) {
                if let Some(found) = resolve_in_dir(&dir, bin_name, false) {
                    return Some(CliBinaryLocation {
                        path: found,
                        source: CliDiscoverySource::LoginShellPath,
                    });
                }
            }
        }
    }

    None
}

fn known_install_dirs(env: &DiscoveryEnv) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if env.is_windows {
        if let Some(home) = &env.home_dir {
            dirs.push(home.join(".local").join("bin"));
            dirs.push(home.join(".opencode").join("bin"));
            dirs.push(home.join(".claude").join("local"));
            dirs.push(home.join(".bun").join("bin"));
            dirs.push(home.join("scoop").join("shims"));
            dirs.push(home.join(".cargo").join("bin"));
        }
        if let Some(local) = &env.local_app_data {
            dirs.push(local.join("Programs"));
            dirs.push(local.join("Claude"));
            dirs.push(local.join("opencode"));
            dirs.push(local.join("Volta").join("bin"));
            dirs.push(
                local
                    .join("uv")
                    .join("tools")
                    .join("mistral-vibe")
                    .join("Scripts"),
            );
        }
        if let Some(roaming) = &env.app_data {
            dirs.push(roaming.join("npm"));
        }
    } else {
        if let Some(home) = &env.home_dir {
            dirs.push(home.join(".local").join("bin"));
            dirs.push(home.join(".opencode").join("bin"));
            dirs.push(home.join(".claude").join("local"));
            dirs.push(
                home.join(".claude")
                    .join("local")
                    .join("node_modules")
                    .join(".bin"),
            );
            dirs.push(home.join(".npm-global").join("bin"));
            dirs.push(home.join(".bun").join("bin"));
            dirs.push(home.join(".volta").join("bin"));
            dirs.push(home.join(".mise").join("shims"));
            dirs.push(home.join(".asdf").join("shims"));
            dirs.push(home.join(".cargo").join("bin"));
            dirs.push(
                home.join(".local")
                    .join("share")
                    .join("uv")
                    .join("tools")
                    .join("mistral-vibe")
                    .join("bin"),
            );
            dirs.push(
                home.join(".local")
                    .join("pipx")
                    .join("venvs")
                    .join("mistral-vibe")
                    .join("bin"),
            );
            dirs.extend(nvm_node_bin_dirs(home));
        }
        if env.is_macos {
            dirs.push(PathBuf::from("/opt/homebrew/bin"));
        }
        dirs.push(PathBuf::from("/usr/local/bin"));
        if env.is_linux {
            dirs.push(PathBuf::from("/home/linuxbrew/.linuxbrew/bin"));
        }
        dirs.push(PathBuf::from("/usr/bin"));
    }
    dirs
}

/// Lists `~/.nvm/versions/node/*/bin` sorted from highest semver to lowest.
fn nvm_node_bin_dirs(home: &Path) -> Vec<PathBuf> {
    let base = home.join(".nvm").join("versions").join("node");
    let Ok(entries) = fs::read_dir(&base) else {
        return Vec::new();
    };
    let mut versions: Vec<(Option<semver::Version>, String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let bin_dir = entry.path().join("bin");
        if bin_dir.is_dir() {
            let parsed = semver::Version::parse(name.trim_start_matches(['v', 'V'])).ok();
            versions.push((parsed, name, bin_dir));
        }
    }
    versions.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    versions.into_iter().map(|(_, _, p)| p).collect()
}

fn split_search_paths(raw: &OsStr, is_windows: bool) -> Vec<PathBuf> {
    if is_windows == cfg!(windows) {
        std::env::split_paths(raw)
            .filter(|p| !p.as_os_str().is_empty())
            .collect()
    } else if is_windows {
        raw.to_string_lossy()
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect()
    } else {
        split_colon_paths_preserving_drive_letters(&raw.to_string_lossy())
    }
}

/// Splits a `:`-delimited Unix `PATH` string while keeping Windows drive prefixes (`C:\...`)
/// intact when cross-platform tests simulate Unix discovery on a Windows host.
fn split_colon_paths_preserving_drive_letters(text: &str) -> Vec<PathBuf> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b':' {
            let is_drive_colon = i == start + 1
                && bytes[start].is_ascii_alphabetic()
                && bytes.get(i + 1).is_some_and(|&b| b == b'\\' || b == b'/');
            if !is_drive_colon {
                let seg = text[start..i].trim();
                if !seg.is_empty() {
                    out.push(PathBuf::from(seg));
                }
                start = i + 1;
            }
        }
        i += 1;
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        out.push(PathBuf::from(tail));
    }
    out
}

fn resolve_explicit_path(path: &Path, is_windows: bool) -> Option<PathBuf> {
    if is_executable_file(path, is_windows) {
        return Some(path.to_path_buf());
    }
    if is_windows && path.extension().is_none() {
        for ext in ["exe", "cmd", "bat"] {
            let cand = path.with_extension(ext);
            if is_executable_file(&cand, true) {
                return Some(cand);
            }
        }
    }
    None
}

fn resolve_in_dir(dir: &Path, binary_name: &str, is_windows: bool) -> Option<PathBuf> {
    if is_windows {
        for suffix in [".exe", ".cmd", ".bat", ""] {
            let cand = dir.join(format!("{binary_name}{suffix}"));
            if is_executable_file(&cand, true) {
                return Some(cand);
            }
        }
        None
    } else {
        let cand = dir.join(binary_name);
        is_executable_file(&cand, false).then_some(cand)
    }
}

fn is_executable_file(path: &Path, is_windows: bool) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    if is_windows {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Builds a merged `PATH` string for spawned CLI subprocesses so Node/Python/Bun runtimes
/// installed via Homebrew, nvm, volta, or user dirs remain reachable from GUI launches.
pub fn build_child_path(binary: &Path, extra_path: Option<&str>) -> Option<OsString> {
    let mut entries: Vec<PathBuf> = Vec::new();
    let mut push_unique = |dir: PathBuf| {
        if !dir.as_os_str().is_empty() && !entries.contains(&dir) {
            entries.push(dir);
        }
    };

    if let Some(parent) = binary.parent() {
        push_unique(parent.to_path_buf());
    }
    if let Some(current) = std::env::var_os("PATH") {
        for p in std::env::split_paths(&current) {
            push_unique(p);
        }
    }
    if let Some(extra) = extra_path {
        for p in std::env::split_paths(extra) {
            push_unique(p);
        }
    } else if let Some(shell_path) = cached_login_shell_path() {
        for p in std::env::split_paths(shell_path) {
            push_unique(p);
        }
    }
    for p in known_install_dirs(&DiscoveryEnv::host(None)) {
        if p.is_dir() {
            push_unique(p);
        }
    }

    std::env::join_paths(entries).ok()
}

/// Constructs a hidden [`Command`] for `binary`, handling Windows `.cmd`/`.bat` shims safely.
fn build_cli_command(binary: &Path, args: &[String], extra_path: Option<&str>) -> Command {
    let mut cmd = if cfg!(windows)
        && binary
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("cmd") || e.eq_ignore_ascii_case("bat"))
    {
        let mut c = new_hidden_command("cmd.exe");
        c.arg("/D").arg("/C").arg(binary);
        for a in args {
            c.arg(a);
        }
        c
    } else {
        let mut c = new_hidden_command(binary);
        c.args(args);
        c
    };

    if let Some(path_val) = build_child_path(binary, extra_path) {
        cmd.env("PATH", path_val);
    }
    cmd
}

// ---------------------------------------------------------------------------
// Scratch empty working directory (RAII, zero project files visible to CLI)
// ---------------------------------------------------------------------------

struct EmptyScratchDir {
    path: PathBuf,
}

impl EmptyScratchDir {
    fn create() -> std::io::Result<Self> {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let pid = std::process::id();
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("hipparchia-cli-scratch-{pid}-{n}"));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for EmptyScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// ---------------------------------------------------------------------------
// Preflight probe results
// ---------------------------------------------------------------------------

/// High-level readiness state returned by probing a CLI agent binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliProbeState {
    Ready,
    NotInstalled,
    NotLoggedIn {
        command_hint: String,
        detail: String,
    },
    Failed {
        detail: String,
    },
}

/// Complete preflight probe result for a CLI agent tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliProbeOutcome {
    pub tool: CliAgentTool,
    pub state: CliProbeState,
    pub binary_path: Option<PathBuf>,
    pub version: Option<String>,
    pub auth_summary: Option<String>,
    pub available_models: Vec<String>,
}

/// Runs a lightweight non-LLM probe for `tool` (discovery + `--version` + auth/models).
pub fn probe_cli_tool(tool: CliAgentTool, explicit_override: Option<&Path>) -> CliProbeOutcome {
    let env = DiscoveryEnv::host(explicit_override.map(Path::to_path_buf));
    probe_cli_tool_with_env(tool, &env, DEFAULT_CLI_PROBE_TIMEOUT)
}

/// Deterministic probe helper accepting an injectable [`DiscoveryEnv`] and timeout.
pub fn probe_cli_tool_with_env(
    tool: CliAgentTool,
    env: &DiscoveryEnv,
    timeout: Duration,
) -> CliProbeOutcome {
    let Some(loc) = discover_cli_binary_with_env(tool, env) else {
        return CliProbeOutcome {
            tool,
            state: CliProbeState::NotInstalled,
            binary_path: None,
            version: None,
            auth_summary: None,
            available_models: Vec::new(),
        };
    };

    let extra_path = env
        .login_shell_path
        .as_deref()
        .map(|p| p.to_string_lossy().into_owned());
    let backend = backend_for_tool(tool, None);
    backend.probe(&loc.path, extra_path.as_deref(), timeout)
}

struct SimpleCommandOutput {
    status_ok: bool,
    status_summary: String,
    stdout: String,
    stderr: String,
    timed_out: bool,
}

fn run_simple_probe_command(
    binary: &Path,
    args: &[String],
    extra_path: Option<&str>,
    timeout: Duration,
) -> Result<SimpleCommandOutput, String> {
    let scratch = EmptyScratchDir::create().map_err(|e| e.to_string())?;
    let mut cmd = build_cli_command(binary, args, extra_path);
    cmd.current_dir(scratch.path())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = ManagedChild::spawn(&mut cmd).map_err(|e| e.to_string())?;
    let stdout = child
        .take_stdout()
        .ok_or_else(|| "missing stdout pipe".to_string())?;
    let stderr = child
        .take_stderr()
        .ok_or_else(|| "missing stderr pipe".to_string())?;

    let out_handle = thread::Builder::new()
        .name("hipparchia-cli-probe-out".into())
        .spawn(move || {
            let mut s = String::new();
            let mut r = BufReader::new(stdout);
            let _ = std::io::Read::read_to_string(&mut r, &mut s);
            s
        })
        .map_err(|e| e.to_string())?;

    let err_handle = thread::Builder::new()
        .name("hipparchia-cli-probe-err".into())
        .spawn(move || {
            let mut s = String::new();
            let mut r = BufReader::new(stderr);
            let _ = std::io::Read::read_to_string(&mut r, &mut s);
            s
        })
        .map_err(|e| e.to_string())?;

    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    let mut status_ok = false;
    let status_summary;

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                status_ok = status.success();
                status_summary = format!("{status}");
                break;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    status_summary = "timed out".to_string();
                    child.terminate(CLI_CANCEL_GRACE);
                    break;
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                child.terminate(CLI_CANCEL_GRACE);
                let _ = out_handle.join();
                let _ = err_handle.join();
                return Err(e.to_string());
            }
        }
    }

    let stdout_text = out_handle.join().unwrap_or_default();
    let stderr_text = err_handle.join().unwrap_or_default();
    Ok(SimpleCommandOutput {
        status_ok,
        status_summary,
        stdout: stdout_text,
        stderr: stderr_text,
        timed_out,
    })
}

fn first_non_empty_line(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(str::to_string)
}

// ---------------------------------------------------------------------------
// Error classification helpers
// ---------------------------------------------------------------------------

fn looks_like_auth_error(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("not logged in")
        || lower.contains("not signed in")
        || lower.contains("auth_required")
        || lower.contains("authentication required")
        || lower.contains("unauthorized")
        || lower.contains("invalid api key")
        || lower.contains("invalid_api_key")
        || lower.contains("missing api key")
        || lower.contains("mistral_api_key")
        || lower.contains("anthropic_api_key")
        || lower.contains("please run `claude auth login`")
        || lower.contains("claude login")
        || lower.contains("opencode auth login")
        || lower.contains("login expired")
        || lower.contains("token expired")
        || lower.contains("http 401")
}

fn looks_like_rate_limit(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("rate limit")
        || lower.contains("rate_limit")
        || lower.contains("usage limit")
        || lower.contains("free usage limit")
        || lower.contains("quota exceeded")
        || lower.contains("too many requests")
        || lower.contains("overloaded")
        || lower.contains("http 429")
        || lower.contains("status 429")
}

fn classify_cli_failure(
    tool: CliAgentTool,
    exit_summary: &str,
    message: &str,
    stderr_tail: &str,
    http_status: Option<u64>,
) -> CliAgentError {
    let combined = format!("{message}\n{stderr_tail}");
    if http_status == Some(429) || looks_like_rate_limit(&combined) {
        let detail = if !message.trim().is_empty() {
            message.trim().to_string()
        } else {
            stderr_tail.trim().to_string()
        };
        return CliAgentError::RateLimited { tool, detail };
    }
    if http_status == Some(401) || http_status == Some(403) || looks_like_auth_error(&combined) {
        let detail = if !message.trim().is_empty() {
            message.trim().to_string()
        } else {
            stderr_tail.trim().to_string()
        };
        return CliAgentError::NotLoggedIn {
            tool,
            command_hint: cli_login_hint(tool).to_string(),
            detail,
        };
    }
    CliAgentError::ProcessFailed {
        tool,
        exit_summary: exit_summary.to_string(),
        stderr_tail: stderr_tail.trim().to_string(),
        detail: message.trim().to_string(),
    }
}

// ---------------------------------------------------------------------------
// Prompt formatting for CLI stdin / ACP prompts
// ---------------------------------------------------------------------------

/// Formats conversation history + current user prompt for tools that accept `--system-prompt`
/// separately (such as Claude Code).
pub fn format_user_prompt_with_history(prompt: &AssembledPrompt) -> String {
    if prompt.history_messages.is_empty() {
        return prompt.user_prompt.clone();
    }
    let mut out = String::from("Previous conversation in this sketch session:\n");
    for msg in &prompt.history_messages {
        let role = if msg.role == "assistant" {
            "Coach"
        } else {
            "User"
        };
        out.push_str(role);
        out.push_str(": ");
        out.push_str(msg.content.trim());
        out.push('\n');
    }
    out.push_str("\nCurrent request:\n");
    out.push_str(&prompt.user_prompt);
    out
}

/// Formats combined system instructions + history + user prompt for tools without a separate
/// `--system-prompt` flag (such as OpenCode ACP and Mistral Vibe `-p`).
pub fn format_combined_cli_prompt(prompt: &AssembledPrompt, include_history: bool) -> String {
    let mut out = String::new();
    out.push_str("Follow these Hipparchia Coach instructions strictly:\n");
    out.push_str(&prompt.system_prompt);
    out.push_str("\n\n---\n\n");
    if include_history {
        out.push_str(&format_user_prompt_with_history(prompt));
    } else {
        out.push_str(&prompt.user_prompt);
    }
    out
}

// ---------------------------------------------------------------------------
// Shared managed stderr drain + watchdog monitor
// ---------------------------------------------------------------------------

fn spawn_stderr_drain(stderr: std::process::ChildStderr) -> thread::JoinHandle<String> {
    thread::Builder::new()
        .name("hipparchia-cli-stderr".into())
        .spawn(move || {
            let mut ring: VecDeque<String> = VecDeque::with_capacity(MAX_STDERR_LINES);
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                if ring.len() >= MAX_STDERR_LINES {
                    ring.pop_front();
                }
                ring.push_back(line);
            }
            ring.into_iter().collect::<Vec<_>>().join("\n")
        })
        .expect("spawn stderr drain thread")
}

struct WatchdogOutcome {
    timed_out_phase: Mutex<Option<CliTimeoutPhase>>,
    cancelled: AtomicBool,
}

struct WatchdogHandle {
    done: Arc<AtomicBool>,
    saw_event: Arc<AtomicBool>,
    last_activity_ms: Arc<AtomicU64>,
    start: Instant,
    outcome: Arc<WatchdogOutcome>,
    thread: Option<thread::JoinHandle<()>>,
}

impl WatchdogHandle {
    fn start(
        child: Arc<Mutex<Option<ManagedChild>>>,
        cancel_flag: Arc<AtomicBool>,
        timeouts: CliTimeouts,
    ) -> Self {
        let start = Instant::now();
        let done = Arc::new(AtomicBool::new(false));
        let saw_event = Arc::new(AtomicBool::new(false));
        let last_activity_ms = Arc::new(AtomicU64::new(0));
        let outcome = Arc::new(WatchdogOutcome {
            timed_out_phase: Mutex::new(None),
            cancelled: AtomicBool::new(false),
        });

        let done_c = Arc::clone(&done);
        let saw_c = Arc::clone(&saw_event);
        let last_c = Arc::clone(&last_activity_ms);
        let outcome_c = Arc::clone(&outcome);

        let handle = thread::Builder::new()
            .name("hipparchia-cli-watchdog".into())
            .spawn(move || {
                while !done_c.load(Ordering::Relaxed) {
                    if cancel_flag.load(Ordering::Relaxed) {
                        outcome_c.cancelled.store(true, Ordering::Relaxed);
                        if let Some(mut c) = child.lock().unwrap_or_else(|e| e.into_inner()).take()
                        {
                            c.terminate(CLI_CANCEL_GRACE);
                        }
                        return;
                    }

                    let elapsed = start.elapsed();
                    let phase = if elapsed >= timeouts.overall {
                        Some(CliTimeoutPhase::Overall)
                    } else if !saw_c.load(Ordering::Relaxed) && elapsed >= timeouts.startup {
                        Some(CliTimeoutPhase::Startup)
                    } else if saw_c.load(Ordering::Relaxed) {
                        let last_ms = last_c.load(Ordering::Relaxed);
                        let now_ms = elapsed.as_millis().min(u64::MAX as u128) as u64;
                        if Duration::from_millis(now_ms.saturating_sub(last_ms)) >= timeouts.idle {
                            Some(CliTimeoutPhase::Idle)
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    if let Some(phase) = phase {
                        *outcome_c
                            .timed_out_phase
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Some(phase);
                        if let Some(mut c) = child.lock().unwrap_or_else(|e| e.into_inner()).take()
                        {
                            c.terminate(CLI_CANCEL_GRACE);
                        }
                        return;
                    }

                    thread::sleep(Duration::from_millis(30));
                }
            })
            .ok();

        Self {
            done,
            saw_event,
            last_activity_ms,
            start,
            outcome,
            thread: handle,
        }
    }

    fn note_activity(&self) {
        self.saw_event.store(true, Ordering::Relaxed);
        let ms = self.start.elapsed().as_millis().min(u64::MAX as u128) as u64;
        self.last_activity_ms.store(ms, Ordering::Relaxed);
    }

    fn finish(mut self) -> (bool, Option<CliTimeoutPhase>) {
        self.done.store(true, Ordering::Relaxed);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
        let cancelled = self.outcome.cancelled.load(Ordering::Relaxed);
        let timed_out = *self
            .outcome
            .timed_out_phase
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        (cancelled, timed_out)
    }
}

impl Drop for WatchdogHandle {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Relaxed);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

// ---------------------------------------------------------------------------
// CliAgentBackend trait & request struct
// ---------------------------------------------------------------------------

/// Input parameters for a single CLI Coach turn.
pub struct CliTurnRequest<'a> {
    pub binary: &'a Path,
    pub model: Option<&'a str>,
    pub prompt: &'a AssembledPrompt,
    pub conversation_key: &'a str,
    pub timeouts: CliTimeouts,
    pub extra_path: Option<&'a str>,
    /// `Some` only for agent edit turns: Hipparchia's per-turn MCP server to connect to.
    /// `None` keeps the read-only phase-1 behaviour exactly.
    pub agent: Option<&'a AgentLaunch>,
}

/// Connection details for Hipparchia's per-turn MCP server in agent edit mode.
#[derive(Clone, PartialEq, Eq)]
pub struct AgentLaunch {
    pub mcp_url: String,
    bearer_token: String,
}

impl AgentLaunch {
    pub fn new(mcp_url: String, bearer_token: String) -> Self {
        Self {
            mcp_url,
            bearer_token,
        }
    }

    /// `Authorization` header value for the MCP server.
    pub fn authorization_header(&self) -> String {
        format!("Bearer {}", self.bearer_token)
    }
}

impl fmt::Debug for AgentLaunch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The bearer token is never logged.
        f.debug_struct("AgentLaunch")
            .field("mcp_url", &self.mcp_url)
            .field("bearer_token", &"[REDACTED]")
            .finish()
    }
}

/// Thin adapter trait for read-only CLI coding agents.
pub trait CliAgentBackend: Send + Sync {
    fn tool(&self) -> CliAgentTool;

    /// Whether this backend can run agent edit turns with every built-in tool disabled
    /// and only Hipparchia's MCP server available.
    fn supports_agent_mode(&self) -> bool {
        false
    }

    fn probe(&self, binary: &Path, extra_path: Option<&str>, timeout: Duration) -> CliProbeOutcome;

    fn run_turn(
        &self,
        req: &CliTurnRequest<'_>,
        cancel_flag: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<String, CliAgentError>;
}

/// Returns the concrete [`CliAgentBackend`] for `tool`.
pub fn backend_for_tool(
    tool: CliAgentTool,
    opencode_session: Option<SharedOpenCodeSession>,
) -> Box<dyn CliAgentBackend> {
    match tool {
        CliAgentTool::Claude => Box::new(ClaudeBackend),
        CliAgentTool::OpenCode => Box::new(OpenCodeBackend::new(
            opencode_session.unwrap_or_else(new_shared_opencode_session),
        )),
        CliAgentTool::MistralVibe => Box::new(MistralVibeBackend),
    }
}

/// Executes a CLI Coach turn only if `cloud_opted_in` is `true`, guaranteeing no subprocess
/// is ever spawned before explicit user opt-in.
pub fn run_cli_coach_turn_guarded(
    cloud_opted_in: bool,
    backend: &dyn CliAgentBackend,
    req: &CliTurnRequest<'_>,
    cancel_flag: &Arc<AtomicBool>,
    on_delta: &mut dyn FnMut(&str),
) -> Result<String, CliAgentError> {
    if !cloud_opted_in {
        return Err(CliAgentError::OptInRequired);
    }
    backend.run_turn(req, cancel_flag, on_delta)
}

// ---------------------------------------------------------------------------
// Adapter 1: Claude Code (`claude -p --output-format stream-json`)
// ---------------------------------------------------------------------------

pub struct ClaudeBackend;

/// Incremental parser state for Claude Code `stream-json` lines.
#[derive(Debug)]
pub struct ClaudeStreamState {
    pub mode: CoachMode,
    pub emitted_text: String,
    pub saw_stream_delta: bool,
    pub fallback_assistant_text: String,
    pub fallback_result_text: String,
    pub rate_limited_message: Option<String>,
    pub error_message: Option<String>,
    pub raw_non_json_lines: Vec<String>,
    guard_stopped: bool,
}

impl Default for ClaudeStreamState {
    fn default() -> Self {
        Self::new(CoachMode::Ask)
    }
}

impl ClaudeStreamState {
    pub fn new(mode: CoachMode) -> Self {
        Self {
            mode,
            emitted_text: String::new(),
            saw_stream_delta: false,
            fallback_assistant_text: String::new(),
            fallback_result_text: String::new(),
            rate_limited_message: None,
            error_message: None,
            raw_non_json_lines: Vec::new(),
            guard_stopped: false,
        }
    }

    fn emit_delta(&mut self, chunk: &str, at_eof: bool, on_delta: &mut dyn FnMut(&str)) {
        if chunk.is_empty() || self.guard_stopped {
            return;
        }
        let mut sink = |s: &str| on_delta(s);
        if apply_stream_guard_chunk(&mut self.emitted_text, chunk, self.mode, at_eof, &mut sink) {
            self.guard_stopped = true;
        }
    }

    /// Finalizes text after EOF, emitting fallback complete message if no streaming deltas arrived.
    pub fn finalize(&mut self, on_delta: &mut dyn FnMut(&str)) -> String {
        if !self.saw_stream_delta {
            let fallback = if !self.fallback_assistant_text.is_empty() {
                self.fallback_assistant_text.clone()
            } else {
                self.fallback_result_text.clone()
            };
            if !fallback.is_empty() {
                self.emit_delta(&fallback, true, on_delta);
            }
        }
        self.emitted_text.clone()
    }
}

/// Parses a single NDJSON line from Claude Code `stream-json`, ignoring unknown keys and types.
pub fn parse_claude_stream_line(
    line: &str,
    state: &mut ClaudeStreamState,
    on_delta: &mut dyn FnMut(&str),
) {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return;
    }
    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
        state.raw_non_json_lines.push(trimmed.to_string());
        return;
    };

    let Some(kind) = val.get("type").and_then(Value::as_str) else {
        return;
    };

    match kind {
        "stream_event" => {
            let Some(event) = val.get("event") else {
                return;
            };
            let ev_type = event.get("type").and_then(Value::as_str).unwrap_or("");
            if ev_type == "content_block_delta" {
                if let Some(delta) = event.get("delta") {
                    let delta_type = delta.get("type").and_then(Value::as_str).unwrap_or("");
                    if delta_type == "text_delta" {
                        if let Some(text) = delta.get("text").and_then(Value::as_str) {
                            if !text.is_empty() {
                                state.saw_stream_delta = true;
                                state.emit_delta(text, false, on_delta);
                            }
                        }
                    }
                }
            } else if ev_type == "error" {
                if let Some(msg) = extract_error_text(event) {
                    state.error_message = Some(msg);
                }
            }
        }
        "assistant" => {
            if let Some(text) = extract_claude_assistant_text(&val) {
                if !text.is_empty() {
                    state.fallback_assistant_text = text;
                }
            }
        }
        "rate_limit_event" => {
            // Claude emits rate_limit_event with status="allowed" on normal turns; only treat
            // non-allowed statuses (e.g. "rejected", "rate_limited", "denied") as a limit hit.
            if let Some(info) = val.get("rate_limit_info") {
                let status = info
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("allowed");
                if !status.eq_ignore_ascii_case("allowed")
                    && !status.eq_ignore_ascii_case("allowed_warning")
                {
                    let reason = info
                        .get("message")
                        .and_then(Value::as_str)
                        .or_else(|| info.get("overageDisabledReason").and_then(Value::as_str))
                        .unwrap_or(status);
                    state.rate_limited_message =
                        Some(format!("rate_limit_event ({status}): {reason}"));
                }
            }
        }
        "result" => {
            let is_error = val
                .get("is_error")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || val
                    .get("subtype")
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.starts_with("error"));
            if is_error {
                let msg = val
                    .get("result")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string)
                    .or_else(|| extract_error_text(&val))
                    .unwrap_or_else(|| "Claude Code returned an error result.".to_string());
                state.error_message = Some(msg);
            } else if let Some(res_text) = val.get("result").and_then(Value::as_str) {
                if !res_text.is_empty() {
                    state.fallback_result_text = res_text.to_string();
                }
            }
        }
        "error" => {
            if let Some(msg) = extract_error_text(&val) {
                state.error_message = Some(msg);
            }
        }
        _ => {}
    }
}

fn extract_claude_assistant_text(val: &Value) -> Option<String> {
    let content = val.get("message")?.get("content")?.as_array()?;
    let mut combined = String::new();
    for block in content {
        if block.get("type").and_then(Value::as_str) == Some("text") {
            if let Some(t) = block.get("text").and_then(Value::as_str) {
                combined.push_str(t);
            }
        }
    }
    (!combined.is_empty()).then_some(combined)
}

fn extract_error_text(val: &Value) -> Option<String> {
    if let Some(err) = val.get("error") {
        if let Some(s) = err.as_str() {
            return Some(s.to_string());
        }
        if let Some(msg) = err.get("message").and_then(Value::as_str) {
            return Some(msg.to_string());
        }
    }
    if let Some(errors) = val.get("errors").and_then(Value::as_array) {
        let joined: Vec<&str> = errors.iter().filter_map(Value::as_str).collect();
        if !joined.is_empty() {
            return Some(joined.join("; "));
        }
    }
    val.get("message")
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// Builds the exact command-line arguments for Claude Code read-only streaming mode.
pub fn build_claude_args(system_prompt: &str, model: Option<&str>) -> Vec<String> {
    let mut args = vec![
        "-p".to_string(),
        "--output-format".to_string(),
        "stream-json".to_string(),
        "--verbose".to_string(),
        "--include-partial-messages".to_string(),
        "--tools".to_string(),
        String::new(),
        "--safe-mode".to_string(),
        "--strict-mcp-config".to_string(),
        "--disable-slash-commands".to_string(),
        "--permission-prompts".to_string(),
        "none".to_string(),
        "--no-session-persistence".to_string(),
        "--system-prompt".to_string(),
        system_prompt.to_string(),
    ];
    if let Some(m) = model
        .map(str::trim)
        .filter(|m| !m.is_empty() && !m.eq_ignore_ascii_case("default"))
    {
        args.push("--model".to_string());
        args.push(m.to_string());
    }
    args
}

/// Claude Code tool names for Hipparchia's MCP tools (`mcp__hipparchia__<tool>`).
pub fn claude_agent_allowed_tools() -> Vec<String> {
    AGENT_TOOL_NAMES
        .iter()
        .map(|t| format!("mcp__{MCP_SERVER_NAME}__{t}"))
        .collect()
}

/// Claude Code `--mcp-config` JSON containing only Hipparchia's per-turn HTTP server.
pub fn claude_agent_mcp_config_json(agent: &AgentLaunch) -> String {
    let mut headers = serde_json::Map::new();
    headers.insert(
        "Authorization".to_string(),
        Value::String(agent.authorization_header()),
    );
    let mut servers = serde_json::Map::new();
    servers.insert(
        MCP_SERVER_NAME.to_string(),
        json!({ "type": "http", "url": agent.mcp_url, "headers": Value::Object(headers) }),
    );
    json!({ "mcpServers": Value::Object(servers) }).to_string()
}

/// Builds Claude Code arguments for an agent edit turn.
///
/// Tool-free guarantee: `--tools ""` removes every built-in tool (Bash, Read, Write, Edit,
/// WebFetch, ...), `--strict-mcp-config` ignores every user/project MCP server, and the only
/// MCP server is the one in `mcp_config_path`. `--allowedTools` pre-approves just the five
/// Hipparchia tools, and `--permission-prompts none` denies anything else that would ask.
///
/// Unlike the read-only turn this does not pass `--safe-mode`: with it, Claude Code 2.1.346
/// also drops the `--mcp-config` server (observed: empty `tools` and `mcp_servers` in the
/// `init` event). `--setting-sources ""` takes its place so the user's, project and local
/// settings files (hooks, permission rules) are not loaded.
pub fn build_claude_agent_args(
    system_prompt: &str,
    model: Option<&str>,
    mcp_config_path: &Path,
) -> Vec<String> {
    let mut args = vec![
        "-p".to_string(),
        "--output-format".to_string(),
        "stream-json".to_string(),
        "--verbose".to_string(),
        "--include-partial-messages".to_string(),
        "--tools".to_string(),
        String::new(),
        "--setting-sources".to_string(),
        String::new(),
        "--strict-mcp-config".to_string(),
        "--mcp-config".to_string(),
        mcp_config_path.to_string_lossy().into_owned(),
        "--allowedTools".to_string(),
        claude_agent_allowed_tools().join(","),
        "--disable-slash-commands".to_string(),
        "--permission-prompts".to_string(),
        "none".to_string(),
        "--no-session-persistence".to_string(),
        "--system-prompt".to_string(),
        system_prompt.to_string(),
    ];
    if let Some(m) = model
        .map(str::trim)
        .filter(|m| !m.is_empty() && !m.eq_ignore_ascii_case("default"))
    {
        args.push("--model".to_string());
        args.push(m.to_string());
    }
    args
}

/// Temporary MCP config file for one agent turn, deleted on drop (end of turn, error,
/// or cancel). Created with owner-only permissions on Unix because it holds the token.
pub struct McpConfigFile {
    path: PathBuf,
}

impl McpConfigFile {
    pub fn create(contents: &str) -> std::io::Result<Self> {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let pid = std::process::id();
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("hipparchia-agent-mcp-{pid}-{n}.json"));
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&path)?;
        let guard = Self { path };
        file.write_all(contents.as_bytes())?;
        file.flush()?;
        Ok(guard)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for McpConfigFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

impl CliAgentBackend for ClaudeBackend {
    fn tool(&self) -> CliAgentTool {
        CliAgentTool::Claude
    }

    fn supports_agent_mode(&self) -> bool {
        true
    }

    fn probe(&self, binary: &Path, extra_path: Option<&str>, timeout: Duration) -> CliProbeOutcome {
        let ver_args = vec!["--version".to_string()];
        let ver_out = match run_simple_probe_command(binary, &ver_args, extra_path, timeout) {
            Ok(out) => out,
            Err(err) => {
                return CliProbeOutcome {
                    tool: CliAgentTool::Claude,
                    state: CliProbeState::Failed { detail: err },
                    binary_path: Some(binary.to_path_buf()),
                    version: None,
                    auth_summary: None,
                    available_models: Vec::new(),
                };
            }
        };
        if ver_out.timed_out || !ver_out.status_ok {
            return CliProbeOutcome {
                tool: CliAgentTool::Claude,
                state: CliProbeState::Failed {
                    detail: format!(
                        "`claude --version` failed ({}): {}",
                        ver_out.status_summary,
                        ver_out.stderr.trim()
                    ),
                },
                binary_path: Some(binary.to_path_buf()),
                version: None,
                auth_summary: None,
                available_models: Vec::new(),
            };
        }
        let version =
            first_non_empty_line(&ver_out.stdout).or_else(|| first_non_empty_line(&ver_out.stderr));

        let auth_args = vec!["auth".to_string(), "status".to_string()];
        let has_api_key_env = std::env::var("ANTHROPIC_API_KEY")
            .ok()
            .is_some_and(|v| !v.trim().is_empty());

        let (state, auth_summary) =
            match run_simple_probe_command(binary, &auth_args, extra_path, timeout) {
                Ok(auth_out) if !auth_out.timed_out => {
                    if let Ok(val) = serde_json::from_str::<Value>(auth_out.stdout.trim()) {
                        let logged_in = val
                            .get("loggedIn")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        if logged_in {
                            let method = val
                                .get("authMethod")
                                .and_then(Value::as_str)
                                .unwrap_or("signed in");
                            let sub = val.get("subscriptionType").and_then(Value::as_str);
                            let summary = match sub {
                                Some(s) if !s.is_empty() => format!("{method} ({s})"),
                                _ => method.to_string(),
                            };
                            (CliProbeState::Ready, Some(summary))
                        } else if has_api_key_env {
                            (CliProbeState::Ready, Some("ANTHROPIC_API_KEY".to_string()))
                        } else {
                            (
                                CliProbeState::NotLoggedIn {
                                    command_hint: cli_login_hint(CliAgentTool::Claude).to_string(),
                                    detail: "claude auth status reported loggedIn=false"
                                        .to_string(),
                                },
                                None,
                            )
                        }
                    } else if auth_out.status_ok || has_api_key_env {
                        (CliProbeState::Ready, None)
                    } else {
                        let detail = first_non_empty_line(&auth_out.stderr)
                            .or_else(|| first_non_empty_line(&auth_out.stdout))
                            .unwrap_or_else(|| auth_out.status_summary.clone());
                        (
                            CliProbeState::NotLoggedIn {
                                command_hint: cli_login_hint(CliAgentTool::Claude).to_string(),
                                detail,
                            },
                            None,
                        )
                    }
                }
                _ if has_api_key_env => {
                    (CliProbeState::Ready, Some("ANTHROPIC_API_KEY".to_string()))
                }
                Ok(_) => (CliProbeState::Ready, None),
                Err(_) => (CliProbeState::Ready, None),
            };

        CliProbeOutcome {
            tool: CliAgentTool::Claude,
            state,
            binary_path: Some(binary.to_path_buf()),
            version,
            auth_summary,
            available_models: vec![
                "default".to_string(),
                "sonnet".to_string(),
                "haiku".to_string(),
                "opus".to_string(),
            ],
        }
    }

    fn run_turn(
        &self,
        req: &CliTurnRequest<'_>,
        cancel_flag: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<String, CliAgentError> {
        let scratch = EmptyScratchDir::create().map_err(|e| CliAgentError::ProcessFailed {
            tool: CliAgentTool::Claude,
            exit_summary: "scratch dir creation failed".to_string(),
            stderr_tail: String::new(),
            detail: e.to_string(),
        })?;

        let config_file = match req.agent {
            Some(agent) => Some(
                McpConfigFile::create(&claude_agent_mcp_config_json(agent)).map_err(|e| {
                    CliAgentError::ProcessFailed {
                        tool: CliAgentTool::Claude,
                        exit_summary: "MCP config creation failed".to_string(),
                        stderr_tail: String::new(),
                        detail: e.to_string(),
                    }
                })?,
            ),
            None => None,
        };
        let args = match &config_file {
            Some(cfg) => build_claude_agent_args(&req.prompt.system_prompt, req.model, cfg.path()),
            None => build_claude_args(&req.prompt.system_prompt, req.model),
        };
        // Agent turns stream a plain-language explanation; never cut it at a code fence.
        let stream_mode = if req.agent.is_some() {
            CoachMode::Ask
        } else {
            req.prompt.mode
        };
        let stdin_payload = format_user_prompt_with_history(req.prompt);

        let mut cmd = build_cli_command(req.binary, &args, req.extra_path);
        cmd.current_dir(scratch.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = ManagedChild::spawn(&mut cmd).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                CliAgentError::NotInstalled {
                    tool: CliAgentTool::Claude,
                    detail: e.to_string(),
                }
            } else {
                CliAgentError::ProcessFailed {
                    tool: CliAgentTool::Claude,
                    exit_summary: "spawn failed".to_string(),
                    stderr_tail: String::new(),
                    detail: e.to_string(),
                }
            }
        })?;

        if let Some(mut stdin) = child.take_stdin() {
            let _ = stdin.write_all(stdin_payload.as_bytes());
            let _ = stdin.write_all(b"\n");
            let _ = stdin.flush();
            // Drop stdin immediately so Claude reads EOF and never waits for interactive input.
        }

        let stdout = child
            .take_stdout()
            .ok_or_else(|| CliAgentError::ProtocolError {
                tool: CliAgentTool::Claude,
                detail: "failed to capture stdout".to_string(),
            })?;
        let stderr = child
            .take_stderr()
            .ok_or_else(|| CliAgentError::ProtocolError {
                tool: CliAgentTool::Claude,
                detail: "failed to capture stderr".to_string(),
            })?;
        let stderr_handle = spawn_stderr_drain(stderr);

        let shared_child = Arc::new(Mutex::new(Some(child)));
        let watchdog = WatchdogHandle::start(
            Arc::clone(&shared_child),
            Arc::clone(cancel_flag),
            req.timeouts,
        );

        let mut state = ClaudeStreamState::new(stream_mode);
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    watchdog.note_activity();
                    parse_claude_stream_line(&line, &mut state, on_delta);
                    if state.guard_stopped {
                        if let Some(mut c) = shared_child
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                        {
                            c.terminate(CLI_CANCEL_GRACE);
                        }
                        break;
                    }
                }
                Err(_) => break,
            }
        }

        let (cancelled, timed_out_phase) = watchdog.finish();
        let exit_status = if let Some(mut c) = shared_child
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let status = c.wait().ok();
            c.stop();
            status
        } else {
            None
        };
        let stderr_tail = stderr_handle.join().unwrap_or_default();

        if cancelled || cancel_flag.load(Ordering::Relaxed) {
            return Err(CliAgentError::Cancelled);
        }
        if let Some(phase) = timed_out_phase {
            return Err(CliAgentError::Timeout {
                tool: CliAgentTool::Claude,
                phase,
                detail: stderr_tail,
            });
        }

        let full_text = state.finalize(on_delta);
        // The MCP config (with the bearer token) is no longer needed once Claude exited.
        drop(config_file);

        if let Some(rl_msg) = state.rate_limited_message {
            if full_text.trim().is_empty() || state.error_message.is_some() {
                return Err(CliAgentError::RateLimited {
                    tool: CliAgentTool::Claude,
                    detail: state.error_message.unwrap_or(rl_msg),
                });
            }
        }

        if let Some(err_msg) = state.error_message {
            let exit_summary = exit_status
                .map(|s| format!("{s}"))
                .unwrap_or_else(|| "error result".to_string());
            return Err(classify_cli_failure(
                CliAgentTool::Claude,
                &exit_summary,
                &err_msg,
                &stderr_tail,
                None,
            ));
        }

        if let Some(status) = exit_status {
            if !status.success() && !state.guard_stopped {
                let raw_fallback = state.raw_non_json_lines.join("\n");
                return Err(classify_cli_failure(
                    CliAgentTool::Claude,
                    &format!("{status}"),
                    &raw_fallback,
                    &stderr_tail,
                    None,
                ));
            }
        }

        if full_text.trim().is_empty() {
            return Err(CliAgentError::ProtocolError {
                tool: CliAgentTool::Claude,
                detail: if !stderr_tail.is_empty() {
                    format!("Claude Code produced no text output.\nStderr:\n{stderr_tail}")
                } else {
                    "Claude Code produced no text output.".to_string()
                },
            });
        }

        Ok(full_text)
    }
}

// ---------------------------------------------------------------------------
// Adapter 2: OpenCode (`opencode acp`, hand-written sync JSON-RPC 2.0 client)
// ---------------------------------------------------------------------------

/// Shared persistent OpenCode ACP session (one session per Coach conversation).
pub type SharedOpenCodeSession = Arc<Mutex<Option<OpenCodeAcpSession>>>;

pub fn new_shared_opencode_session() -> SharedOpenCodeSession {
    Arc::new(Mutex::new(None))
}

/// Stops and drops any live OpenCode ACP session (e.g. on `[CLEAR]`, engine/tool/model
/// switch, sketch change, or Coach close).
pub fn reset_opencode_session(shared: &SharedOpenCodeSession) {
    let mut guard = shared.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(mut sess) = guard.take() {
        sess.stop();
    }
}

/// Active persistent `opencode acp` subprocess + JSON-RPC session state.
pub struct OpenCodeAcpSession {
    binary: PathBuf,
    model: Option<String>,
    conversation_key: String,
    session_id: String,
    next_rpc_id: u64,
    turn_count: u64,
    child: Arc<Mutex<Option<ManagedChild>>>,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    stderr_handle: Option<thread::JoinHandle<String>>,
    /// Agent edit session: Hipparchia's MCP tools are allowed, everything else is denied.
    agent_mode: bool,
    _scratch: EmptyScratchDir,
}

impl OpenCodeAcpSession {
    fn matches(&self, binary: &Path, model: Option<&str>, conversation_key: &str) -> bool {
        if self.agent_mode
            || self.binary != binary
            || self.model.as_deref() != model
            || self.conversation_key != conversation_key
        {
            return false;
        }
        let mut guard = self.child.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_mut().is_some_and(ManagedChild::is_running)
    }

    fn stop(&mut self) {
        if let Some(mut c) = self.child.lock().unwrap_or_else(|e| e.into_inner()).take() {
            c.terminate(DEFAULT_TERMINATE_GRACE);
        }
        if let Some(h) = self.stderr_handle.take() {
            let _ = h.join();
        }
    }

    fn take_stderr_tail(&mut self) -> String {
        if let Some(h) = self.stderr_handle.take() {
            h.join().unwrap_or_default()
        } else {
            String::new()
        }
    }

    fn send_json(&mut self, value: &Value) -> std::io::Result<()> {
        let line = serde_json::to_string(value)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        self.stdin.write_all(line.as_bytes())?;
        self.stdin.write_all(b"\n")?;
        self.stdin.flush()
    }
}

impl Drop for OpenCodeAcpSession {
    fn drop(&mut self) {
        self.stop();
    }
}

pub struct OpenCodeBackend {
    session: SharedOpenCodeSession,
}

impl OpenCodeBackend {
    pub fn new(session: SharedOpenCodeSession) -> Self {
        Self { session }
    }

    fn spawn_session(
        &self,
        req: &CliTurnRequest<'_>,
        cancel_flag: &Arc<AtomicBool>,
    ) -> Result<OpenCodeAcpSession, CliAgentError> {
        let scratch = EmptyScratchDir::create().map_err(|e| CliAgentError::ProcessFailed {
            tool: CliAgentTool::OpenCode,
            exit_summary: "scratch dir creation failed".to_string(),
            stderr_tail: String::new(),
            detail: e.to_string(),
        })?;

        let clean_model = req
            .model
            .map(str::trim)
            .filter(|m| !m.is_empty() && !m.eq_ignore_ascii_case("default"))
            .map(str::to_string);

        let cfg_json = build_opencode_config_json(clean_model.as_deref(), req.agent.is_some());

        let args = vec!["acp".to_string()];
        let mut cmd = build_cli_command(req.binary, &args, req.extra_path);
        cmd.current_dir(scratch.path())
            .env("OPENCODE_DISABLE_PROJECT_CONFIG", "true")
            .env("OPENCODE_CONFIG_CONTENT", cfg_json)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = ManagedChild::spawn(&mut cmd).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                CliAgentError::NotInstalled {
                    tool: CliAgentTool::OpenCode,
                    detail: e.to_string(),
                }
            } else {
                CliAgentError::ProcessFailed {
                    tool: CliAgentTool::OpenCode,
                    exit_summary: "spawn failed".to_string(),
                    stderr_tail: String::new(),
                    detail: e.to_string(),
                }
            }
        })?;

        let stdin = child
            .take_stdin()
            .ok_or_else(|| CliAgentError::ProtocolError {
                tool: CliAgentTool::OpenCode,
                detail: "failed to capture stdin".to_string(),
            })?;
        let stdout = child
            .take_stdout()
            .ok_or_else(|| CliAgentError::ProtocolError {
                tool: CliAgentTool::OpenCode,
                detail: "failed to capture stdout".to_string(),
            })?;
        let stderr = child
            .take_stderr()
            .ok_or_else(|| CliAgentError::ProtocolError {
                tool: CliAgentTool::OpenCode,
                detail: "failed to capture stderr".to_string(),
            })?;
        let stderr_handle = spawn_stderr_drain(stderr);
        let shared_child = Arc::new(Mutex::new(Some(child)));

        let mut session = OpenCodeAcpSession {
            binary: req.binary.to_path_buf(),
            model: clean_model.clone(),
            conversation_key: req.conversation_key.to_string(),
            session_id: String::new(),
            next_rpc_id: 1,
            turn_count: 0,
            child: shared_child,
            stdin,
            stdout: BufReader::new(stdout),
            stderr_handle: Some(stderr_handle),
            agent_mode: req.agent.is_some(),
            _scratch: scratch,
        };

        let init_timeouts = CliTimeouts {
            startup: req.timeouts.startup,
            idle: req.timeouts.startup,
            overall: req
                .timeouts
                .startup
                .saturating_mul(2)
                .min(req.timeouts.overall),
        };
        let watchdog = WatchdogHandle::start(
            Arc::clone(&session.child),
            Arc::clone(cancel_flag),
            init_timeouts,
        );

        // 1. JSON-RPC initialize
        let init_id = session.next_rpc_id;
        session.next_rpc_id += 1;
        let init_req = json!({
            "jsonrpc": "2.0",
            "id": init_id,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": {},
                "clientInfo": {
                    "name": "hipparchia-editor",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            }
        });
        if let Err(e) = session.send_json(&init_req) {
            let (cancelled, timed_out) = watchdog.finish();
            session.stop();
            return Err(map_acp_io_error(
                cancelled,
                timed_out,
                cancel_flag,
                &e.to_string(),
                &session.take_stderr_tail(),
            ));
        }

        let init_res = wait_for_acp_response(&mut session, init_id, &watchdog, &mut |_| {});
        if let Err(err) = init_res {
            let (cancelled, timed_out) = watchdog.finish();
            session.stop();
            let stderr_tail = session.take_stderr_tail();
            return Err(finalize_acp_error(
                err,
                cancelled,
                timed_out,
                cancel_flag,
                &stderr_tail,
            ));
        }

        // 2. JSON-RPC session/new
        let new_id = session.next_rpc_id;
        session.next_rpc_id += 1;
        let new_req = json!({
            "jsonrpc": "2.0",
            "id": new_id,
            "method": "session/new",
            "params": {
                "cwd": session._scratch.path().to_string_lossy(),
                "mcpServers": build_opencode_mcp_servers(req.agent)
            }
        });
        if let Err(e) = session.send_json(&new_req) {
            let (cancelled, timed_out) = watchdog.finish();
            session.stop();
            return Err(map_acp_io_error(
                cancelled,
                timed_out,
                cancel_flag,
                &e.to_string(),
                &session.take_stderr_tail(),
            ));
        }

        let new_val = match wait_for_acp_response(&mut session, new_id, &watchdog, &mut |_| {}) {
            Ok(v) => v,
            Err(err) => {
                let (cancelled, timed_out) = watchdog.finish();
                session.stop();
                let stderr_tail = session.take_stderr_tail();
                return Err(finalize_acp_error(
                    err,
                    cancelled,
                    timed_out,
                    cancel_flag,
                    &stderr_tail,
                ));
            }
        };

        let Some(sid) = new_val
            .get("result")
            .and_then(|r| r.get("sessionId"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            let _ = watchdog.finish();
            session.stop();
            return Err(CliAgentError::ProtocolError {
                tool: CliAgentTool::OpenCode,
                detail: "ACP session/new response did not include sessionId".to_string(),
            });
        };
        session.session_id = sid.to_string();

        let (cancelled, timed_out) = watchdog.finish();
        if cancelled || cancel_flag.load(Ordering::Relaxed) {
            session.stop();
            return Err(CliAgentError::Cancelled);
        }
        if let Some(phase) = timed_out {
            session.stop();
            return Err(CliAgentError::Timeout {
                tool: CliAgentTool::OpenCode,
                phase,
                detail: session.take_stderr_tail(),
            });
        }

        Ok(session)
    }
}

/// `OPENCODE_CONFIG_CONTENT` for a turn: every permission denied; in agent mode only
/// Hipparchia's MCP tools (`hipparchia_*`) are allowed (OpenCode rules are last-match-wins).
pub fn build_opencode_config_json(model: Option<&str>, agent_mode: bool) -> String {
    let mut permission = serde_json::Map::new();
    permission.insert("*".to_string(), Value::String("deny".to_string()));
    if agent_mode {
        permission.insert(
            format!("{MCP_SERVER_NAME}_*"),
            Value::String("allow".to_string()),
        );
    }
    let mut cfg = serde_json::Map::new();
    cfg.insert("permission".to_string(), Value::Object(permission));
    if let Some(m) = model {
        cfg.insert("model".to_string(), Value::String(m.to_string()));
    }
    Value::Object(cfg).to_string()
}

/// ACP `session/new` `mcpServers`: empty for read-only turns, only Hipparchia's HTTP server
/// for agent turns.
pub fn build_opencode_mcp_servers(agent: Option<&AgentLaunch>) -> Value {
    match agent {
        None => json!([]),
        Some(a) => json!([{
            "type": "http",
            "name": MCP_SERVER_NAME,
            "url": a.mcp_url,
            "headers": [ { "name": "Authorization", "value": a.authorization_header() } ]
        }]),
    }
}

/// Returns `true` when an ACP tool call is one of Hipparchia's MCP tools.
fn is_hipparchia_tool_call(tool_call: &Value) -> bool {
    let kind = tool_call
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("other");
    if kind != "other" {
        return false;
    }
    let title = tool_call
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let prefix = format!("{MCP_SERVER_NAME}_");
    AGENT_TOOL_NAMES.iter().any(|t| {
        title == *t
            || title
                .strip_prefix(prefix.as_str())
                .is_some_and(|rest| rest == *t)
    })
}

/// ACP permission answer in agent mode: allow once for Hipparchia's own tools, cancel
/// (deny) everything else.
pub fn agent_permission_outcome(params: &Value) -> Value {
    let tool_call = params.get("toolCall").unwrap_or(&Value::Null);
    if is_hipparchia_tool_call(tool_call) {
        if let Some(option_id) = params
            .get("options")
            .and_then(Value::as_array)
            .and_then(|opts| {
                opts.iter()
                    .find(|o| o.get("kind").and_then(Value::as_str) == Some("allow_once"))
            })
            .and_then(|o| o.get("optionId"))
        {
            return json!({ "outcome": "selected", "optionId": option_id });
        }
    }
    json!({ "outcome": "cancelled" })
}

/// Extracts visible text from an ACP `session/update` notification, returning `Some(text)`
/// for `agent_message_chunk` updates (ignoring thought chunks, command lists, and unknown keys).
pub fn extract_acp_update_text(val: &Value) -> Option<String> {
    if val.get("method").and_then(Value::as_str) != Some("session/update") {
        return None;
    }
    let update = val.get("params")?.get("update")?;
    let kind = update.get("sessionUpdate").and_then(Value::as_str)?;
    if kind != "agent_message_chunk" {
        return None;
    }
    let content = update.get("content")?;
    extract_text_from_content_value(content)
}

fn extract_text_from_content_value(content: &Value) -> Option<String> {
    if let Some(s) = content.as_str() {
        return (!s.is_empty()).then(|| s.to_string());
    }
    if let Some(obj) = content.as_object() {
        let ty = obj.get("type").and_then(Value::as_str).unwrap_or("text");
        if ty == "text" {
            if let Some(t) = obj.get("text").and_then(Value::as_str) {
                return (!t.is_empty()).then(|| t.to_string());
            }
        }
        return None;
    }
    if let Some(arr) = content.as_array() {
        let mut combined = String::new();
        for item in arr {
            if let Some(t) = extract_text_from_content_value(item) {
                combined.push_str(&t);
            }
        }
        return (!combined.is_empty()).then_some(combined);
    }
    None
}

fn wait_for_acp_response(
    session: &mut OpenCodeAcpSession,
    expected_id: u64,
    watchdog: &WatchdogHandle,
    on_text_chunk: &mut dyn FnMut(&str),
) -> Result<Value, CliAgentError> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = session
            .stdout
            .read_line(&mut line)
            .map_err(|e| CliAgentError::ProtocolError {
                tool: CliAgentTool::OpenCode,
                detail: format!("failed reading ACP stream: {e}"),
            })?;
        if n == 0 {
            return Err(CliAgentError::ProcessFailed {
                tool: CliAgentTool::OpenCode,
                exit_summary: "unexpected EOF on ACP stdout".to_string(),
                stderr_tail: String::new(),
                detail: "OpenCode ACP process closed stdout before replying.".to_string(),
            });
        }
        watchdog.note_activity();
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };

        // Handle agent-to-client requests (messages containing both `id` and `method`).
        if let (Some(req_id), Some(method)) =
            (val.get("id"), val.get("method").and_then(Value::as_str))
        {
            if method == "session/request_permission" {
                let outcome = if session.agent_mode {
                    agent_permission_outcome(val.get("params").unwrap_or(&Value::Null))
                } else {
                    json!({ "outcome": "cancelled" })
                };
                let reply = json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "outcome": outcome
                    }
                });
                let _ = session.send_json(&reply);
            } else {
                let unsupported = json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32601,
                        "message": "Tools and filesystem access are disabled in read-only Coach mode."
                    }
                });
                let _ = session.send_json(&unsupported);
            }
            continue;
        }

        // Handle streaming session/update notifications.
        if let Some(chunk) = extract_acp_update_text(&val) {
            on_text_chunk(&chunk);
            continue;
        }

        // Check if this is the response to our RPC request.
        if val.get("id").and_then(Value::as_u64) == Some(expected_id) {
            if let Some(err) = val.get("error") {
                let msg = err
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("OpenCode ACP error");
                let status = err
                    .get("data")
                    .and_then(|d| d.get("status"))
                    .and_then(Value::as_u64);
                return Err(classify_cli_failure(
                    CliAgentTool::OpenCode,
                    "ACP JSON-RPC error",
                    msg,
                    "",
                    status,
                ));
            }
            return Ok(val);
        }
    }
}

fn map_acp_io_error(
    cancelled: bool,
    timed_out: Option<CliTimeoutPhase>,
    cancel_flag: &Arc<AtomicBool>,
    io_detail: &str,
    stderr_tail: &str,
) -> CliAgentError {
    if cancelled || cancel_flag.load(Ordering::Relaxed) {
        return CliAgentError::Cancelled;
    }
    if let Some(phase) = timed_out {
        return CliAgentError::Timeout {
            tool: CliAgentTool::OpenCode,
            phase,
            detail: stderr_tail.to_string(),
        };
    }
    classify_cli_failure(
        CliAgentTool::OpenCode,
        "ACP transport error",
        io_detail,
        stderr_tail,
        None,
    )
}

fn finalize_acp_error(
    err: CliAgentError,
    cancelled: bool,
    timed_out: Option<CliTimeoutPhase>,
    cancel_flag: &Arc<AtomicBool>,
    stderr_tail: &str,
) -> CliAgentError {
    if cancelled || cancel_flag.load(Ordering::Relaxed) {
        return CliAgentError::Cancelled;
    }
    if let Some(phase) = timed_out {
        return CliAgentError::Timeout {
            tool: CliAgentTool::OpenCode,
            phase,
            detail: stderr_tail.to_string(),
        };
    }
    match err {
        CliAgentError::ProcessFailed {
            tool,
            exit_summary,
            detail,
            ..
        } => classify_cli_failure(tool, &exit_summary, &detail, stderr_tail, None),
        other => other,
    }
}

impl CliAgentBackend for OpenCodeBackend {
    fn tool(&self) -> CliAgentTool {
        CliAgentTool::OpenCode
    }

    fn supports_agent_mode(&self) -> bool {
        true
    }

    fn probe(&self, binary: &Path, extra_path: Option<&str>, timeout: Duration) -> CliProbeOutcome {
        let ver_args = vec!["--version".to_string()];
        let ver_out = match run_simple_probe_command(binary, &ver_args, extra_path, timeout) {
            Ok(out) => out,
            Err(err) => {
                return CliProbeOutcome {
                    tool: CliAgentTool::OpenCode,
                    state: CliProbeState::Failed { detail: err },
                    binary_path: Some(binary.to_path_buf()),
                    version: None,
                    auth_summary: None,
                    available_models: Vec::new(),
                };
            }
        };
        if ver_out.timed_out || !ver_out.status_ok {
            return CliProbeOutcome {
                tool: CliAgentTool::OpenCode,
                state: CliProbeState::Failed {
                    detail: format!(
                        "`opencode --version` failed ({}): {}",
                        ver_out.status_summary,
                        ver_out.stderr.trim()
                    ),
                },
                binary_path: Some(binary.to_path_buf()),
                version: None,
                auth_summary: None,
                available_models: Vec::new(),
            };
        }
        let version =
            first_non_empty_line(&ver_out.stdout).or_else(|| first_non_empty_line(&ver_out.stderr));

        let models_args = vec!["models".to_string()];
        let mut models: Vec<String> = Vec::new();
        if let Ok(m_out) = run_simple_probe_command(binary, &models_args, extra_path, timeout) {
            if m_out.status_ok && !m_out.timed_out {
                for line in m_out.stdout.lines() {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() && trimmed.contains('/') && !trimmed.contains(' ') {
                        models.push(trimmed.to_string());
                    }
                }
            }
        }

        if !models.is_empty() {
            return CliProbeOutcome {
                tool: CliAgentTool::OpenCode,
                state: CliProbeState::Ready,
                binary_path: Some(binary.to_path_buf()),
                version,
                auth_summary: Some(format!("{} models configured", models.len())),
                available_models: models,
            };
        }

        // No models reported; inspect `opencode auth list` to give an actionable login hint.
        let auth_args = vec!["auth".to_string(), "list".to_string()];
        let state = match run_simple_probe_command(binary, &auth_args, extra_path, timeout) {
            Ok(a_out) if !a_out.timed_out => {
                let lower = a_out.stdout.to_ascii_lowercase();
                if lower.contains("no authenticated") || a_out.stdout.trim().is_empty() {
                    CliProbeState::NotLoggedIn {
                        command_hint: cli_login_hint(CliAgentTool::OpenCode).to_string(),
                        detail: first_non_empty_line(&a_out.stdout)
                            .unwrap_or_else(|| "no configured providers or models".to_string()),
                    }
                } else {
                    CliProbeState::Ready
                }
            }
            _ => CliProbeState::Ready,
        };

        CliProbeOutcome {
            tool: CliAgentTool::OpenCode,
            state,
            binary_path: Some(binary.to_path_buf()),
            version,
            auth_summary: None,
            available_models: Vec::new(),
        }
    }

    fn run_turn(
        &self,
        req: &CliTurnRequest<'_>,
        cancel_flag: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<String, CliAgentError> {
        let clean_model = req
            .model
            .map(str::trim)
            .filter(|m| !m.is_empty() && !m.eq_ignore_ascii_case("default"));

        // Take existing session if it matches this conversation, binary, and model;
        // otherwise stop any old session and start a fresh one. Agent turns always use a
        // fresh session wired to this turn's MCP server and never reuse or keep one.
        let mut session = if req.agent.is_some() {
            self.spawn_session(req, cancel_flag)?
        } else {
            let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
            match guard.take() {
                Some(existing)
                    if existing.matches(req.binary, clean_model, req.conversation_key) =>
                {
                    existing
                }
                Some(mut stale) => {
                    stale.stop();
                    drop(guard);
                    self.spawn_session(req, cancel_flag)?
                }
                None => {
                    drop(guard);
                    self.spawn_session(req, cancel_flag)?
                }
            }
        };

        let is_first_turn_in_session = session.turn_count == 0;
        let prompt_text = format_combined_cli_prompt(req.prompt, is_first_turn_in_session);

        let prompt_id = session.next_rpc_id;
        session.next_rpc_id += 1;

        let watchdog = WatchdogHandle::start(
            Arc::clone(&session.child),
            Arc::clone(cancel_flag),
            req.timeouts,
        );

        let rpc_req = json!({
            "jsonrpc": "2.0",
            "id": prompt_id,
            "method": "session/prompt",
            "params": {
                "sessionId": session.session_id,
                "prompt": [
                    {
                        "type": "text",
                        "text": prompt_text,
                    }
                ]
            }
        });

        if let Err(e) = session.send_json(&rpc_req) {
            let (cancelled, timed_out) = watchdog.finish();
            session.stop();
            return Err(map_acp_io_error(
                cancelled,
                timed_out,
                cancel_flag,
                &e.to_string(),
                &session.take_stderr_tail(),
            ));
        }

        let mut accumulated = String::new();
        let mut guard_stopped = false;
        // Agent turns stream a plain-language explanation; never cut it at a code fence.
        let prompt_mode = if session.agent_mode {
            CoachMode::Ask
        } else {
            req.prompt.mode
        };

        let rpc_res = wait_for_acp_response(&mut session, prompt_id, &watchdog, &mut |chunk| {
            if guard_stopped || chunk.is_empty() {
                return;
            }
            let mut sink = |s: &str| on_delta(s);
            if apply_stream_guard_chunk(&mut accumulated, chunk, prompt_mode, false, &mut sink) {
                guard_stopped = true;
            }
        });

        let (cancelled, timed_out) = watchdog.finish();

        if cancelled || cancel_flag.load(Ordering::Relaxed) {
            session.stop();
            return Err(CliAgentError::Cancelled);
        }
        if let Some(phase) = timed_out {
            session.stop();
            return Err(CliAgentError::Timeout {
                tool: CliAgentTool::OpenCode,
                phase,
                detail: session.take_stderr_tail(),
            });
        }

        match rpc_res {
            Ok(resp) => {
                // If an ACP server returned final text directly in `result` without streaming chunks,
                // handle that gracefully too.
                if accumulated.trim().is_empty() {
                    if let Some(text) = resp
                        .get("result")
                        .and_then(|r| r.get("content").or_else(|| r.get("text")))
                        .and_then(extract_text_from_content_value)
                    {
                        accumulated.push_str(&text);
                        on_delta(&text);
                    }
                }
                if accumulated.trim().is_empty() {
                    session.stop();
                    return Err(CliAgentError::ProtocolError {
                        tool: CliAgentTool::OpenCode,
                        detail: "OpenCode ACP completed without emitting any text.".to_string(),
                    });
                }
                session.turn_count += 1;
                if session.agent_mode {
                    session.stop();
                    return Ok(accumulated);
                }
                // Keep the warm session for follow-up turns in the same Coach conversation.
                let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
                *guard = Some(session);
                Ok(accumulated)
            }
            Err(err) => {
                session.stop();
                let stderr_tail = session.take_stderr_tail();
                Err(finalize_acp_error(
                    err,
                    cancelled,
                    timed_out,
                    cancel_flag,
                    &stderr_tail,
                ))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Adapter 3: Mistral Vibe (`vibe --output streaming --disabled-tools "*" -p`)
// Note: built from official Mistral Vibe CLI docs; untested against real `vibe`.
// ---------------------------------------------------------------------------

pub struct MistralVibeBackend;

/// Incremental parser state for Mistral Vibe `--output streaming` NDJSON output.
#[derive(Debug)]
pub struct VibeStreamState {
    pub mode: CoachMode,
    pub emitted_text: String,
    pub error_message: Option<String>,
    pub raw_non_json_lines: Vec<String>,
    guard_stopped: bool,
}

impl Default for VibeStreamState {
    fn default() -> Self {
        Self::new(CoachMode::Ask)
    }
}

impl VibeStreamState {
    pub fn new(mode: CoachMode) -> Self {
        Self {
            mode,
            emitted_text: String::new(),
            error_message: None,
            raw_non_json_lines: Vec::new(),
            guard_stopped: false,
        }
    }

    fn emit_chunk(&mut self, chunk: &str, on_delta: &mut dyn FnMut(&str)) {
        if chunk.is_empty() || self.guard_stopped {
            return;
        }
        let mut sink = |s: &str| on_delta(s);
        if apply_stream_guard_chunk(&mut self.emitted_text, chunk, self.mode, false, &mut sink) {
            self.guard_stopped = true;
        }
    }
}

/// Builds command-line arguments for Mistral Vibe read-only programmatic mode.
///
/// Places `-p` last with no inline text so Vibe reads the prompt from `stdin`.
/// Passes `--disabled-tools "*"` and `--max-turns 1`, and intentionally omits `--auto-approve`.
pub fn build_mistral_vibe_args(model: Option<&str>) -> Vec<String> {
    let mut args = vec![
        "--output".to_string(),
        "streaming".to_string(),
        "--disabled-tools".to_string(),
        "*".to_string(),
        "--max-turns".to_string(),
        "1".to_string(),
    ];
    if let Some(m) = model
        .map(str::trim)
        .filter(|m| !m.is_empty() && !m.eq_ignore_ascii_case("default"))
    {
        args.push("--model".to_string());
        args.push(m.to_string());
    }
    args.push("-p".to_string());
    args
}

/// Parses a single NDJSON line from Mistral Vibe `--output streaming`, ignoring unknown keys.
pub fn parse_mistral_vibe_stream_line(
    line: &str,
    state: &mut VibeStreamState,
    on_delta: &mut dyn FnMut(&str),
) {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return;
    }
    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
        state.raw_non_json_lines.push(trimmed.to_string());
        return;
    };

    if val.get("type").and_then(Value::as_str) == Some("error") || val.get("error").is_some() {
        if let Some(msg) = extract_error_text(&val) {
            state.error_message = Some(msg);
        }
        return;
    }

    // Standard documented Vibe streaming message object: {"role": "assistant", "content": "..."}
    if let Some(role) = val.get("role").and_then(Value::as_str) {
        if role == "assistant" {
            if let Some(content) = val.get("content") {
                if let Some(text) = extract_text_from_content_value(content) {
                    state.emit_chunk(&text, on_delta);
                }
            }
        }
        return;
    }

    // Defensive support for delta-style JSON events if newer Vibe versions emit them.
    if let Some(delta_text) = val
        .get("delta")
        .and_then(|d| d.get("text").or_else(|| d.get("content")))
        .and_then(Value::as_str)
    {
        state.emit_chunk(delta_text, on_delta);
    }
}

impl CliAgentBackend for MistralVibeBackend {
    fn tool(&self) -> CliAgentTool {
        CliAgentTool::MistralVibe
    }

    fn probe(&self, binary: &Path, extra_path: Option<&str>, timeout: Duration) -> CliProbeOutcome {
        let ver_args = vec!["--version".to_string()];
        let ver_out = match run_simple_probe_command(binary, &ver_args, extra_path, timeout) {
            Ok(out) => out,
            Err(err) => {
                return CliProbeOutcome {
                    tool: CliAgentTool::MistralVibe,
                    state: CliProbeState::Failed { detail: err },
                    binary_path: Some(binary.to_path_buf()),
                    version: None,
                    auth_summary: None,
                    available_models: Vec::new(),
                };
            }
        };
        if ver_out.timed_out || !ver_out.status_ok {
            return CliProbeOutcome {
                tool: CliAgentTool::MistralVibe,
                state: CliProbeState::Failed {
                    detail: format!(
                        "`vibe --version` failed ({}): {}",
                        ver_out.status_summary,
                        ver_out.stderr.trim()
                    ),
                },
                binary_path: Some(binary.to_path_buf()),
                version: None,
                auth_summary: None,
                available_models: Vec::new(),
            };
        }
        let version =
            first_non_empty_line(&ver_out.stdout).or_else(|| first_non_empty_line(&ver_out.stderr));

        let has_env_key = std::env::var("MISTRAL_API_KEY")
            .ok()
            .is_some_and(|v| !v.trim().is_empty());
        let has_vibe_files = dirs::home_dir().is_some_and(|home| {
            home.join(".vibe").join(".env").is_file()
                || home.join(".vibe").join("config.toml").is_file()
        });
        let auth_summary = if has_env_key {
            Some("MISTRAL_API_KEY (untested)".to_string())
        } else if has_vibe_files {
            Some("~/.vibe config (untested)".to_string())
        } else {
            Some("untested — ensure `vibe --setup` or MISTRAL_API_KEY".to_string())
        };

        CliProbeOutcome {
            tool: CliAgentTool::MistralVibe,
            state: CliProbeState::Ready,
            binary_path: Some(binary.to_path_buf()),
            version,
            auth_summary,
            available_models: vec!["default".to_string(), "devstral-2".to_string()],
        }
    }

    fn run_turn(
        &self,
        req: &CliTurnRequest<'_>,
        cancel_flag: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<String, CliAgentError> {
        let scratch = EmptyScratchDir::create().map_err(|e| CliAgentError::ProcessFailed {
            tool: CliAgentTool::MistralVibe,
            exit_summary: "scratch dir creation failed".to_string(),
            stderr_tail: String::new(),
            detail: e.to_string(),
        })?;

        let args = build_mistral_vibe_args(req.model);
        let stdin_payload = format_combined_cli_prompt(req.prompt, true);

        let mut cmd = build_cli_command(req.binary, &args, req.extra_path);
        cmd.current_dir(scratch.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = ManagedChild::spawn(&mut cmd).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                CliAgentError::NotInstalled {
                    tool: CliAgentTool::MistralVibe,
                    detail: e.to_string(),
                }
            } else {
                CliAgentError::ProcessFailed {
                    tool: CliAgentTool::MistralVibe,
                    exit_summary: "spawn failed".to_string(),
                    stderr_tail: String::new(),
                    detail: e.to_string(),
                }
            }
        })?;

        if let Some(mut stdin) = child.take_stdin() {
            let _ = stdin.write_all(stdin_payload.as_bytes());
            let _ = stdin.write_all(b"\n");
            let _ = stdin.flush();
        }

        let stdout = child
            .take_stdout()
            .ok_or_else(|| CliAgentError::ProtocolError {
                tool: CliAgentTool::MistralVibe,
                detail: "failed to capture stdout".to_string(),
            })?;
        let stderr = child
            .take_stderr()
            .ok_or_else(|| CliAgentError::ProtocolError {
                tool: CliAgentTool::MistralVibe,
                detail: "failed to capture stderr".to_string(),
            })?;
        let stderr_handle = spawn_stderr_drain(stderr);

        let shared_child = Arc::new(Mutex::new(Some(child)));
        let watchdog = WatchdogHandle::start(
            Arc::clone(&shared_child),
            Arc::clone(cancel_flag),
            req.timeouts,
        );

        let mut state = VibeStreamState::new(req.prompt.mode);
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    watchdog.note_activity();
                    parse_mistral_vibe_stream_line(&line, &mut state, on_delta);
                    if state.guard_stopped {
                        if let Some(mut c) = shared_child
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                        {
                            c.terminate(CLI_CANCEL_GRACE);
                        }
                        break;
                    }
                }
                Err(_) => break,
            }
        }

        let (cancelled, timed_out_phase) = watchdog.finish();
        let exit_status = if let Some(mut c) = shared_child
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let status = c.wait().ok();
            c.stop();
            status
        } else {
            None
        };
        let stderr_tail = stderr_handle.join().unwrap_or_default();

        if cancelled || cancel_flag.load(Ordering::Relaxed) {
            return Err(CliAgentError::Cancelled);
        }
        if let Some(phase) = timed_out_phase {
            return Err(CliAgentError::Timeout {
                tool: CliAgentTool::MistralVibe,
                phase,
                detail: stderr_tail,
            });
        }
        if let Some(err_msg) = state.error_message {
            let exit_summary = exit_status
                .map(|s| format!("{s}"))
                .unwrap_or_else(|| "error result".to_string());
            return Err(classify_cli_failure(
                CliAgentTool::MistralVibe,
                &exit_summary,
                &err_msg,
                &stderr_tail,
                None,
            ));
        }
        if let Some(status) = exit_status {
            if !status.success() && !state.guard_stopped {
                let raw_fallback = state.raw_non_json_lines.join("\n");
                return Err(classify_cli_failure(
                    CliAgentTool::MistralVibe,
                    &format!("{status}"),
                    &raw_fallback,
                    &stderr_tail,
                    None,
                ));
            }
        }
        if state.emitted_text.trim().is_empty() {
            return Err(CliAgentError::ProtocolError {
                tool: CliAgentTool::MistralVibe,
                detail: if !stderr_tail.is_empty() {
                    format!("Mistral Vibe produced no text output.\nStderr:\n{stderr_tail}")
                } else {
                    "Mistral Vibe produced no text output.".to_string()
                },
            });
        }

        Ok(state.emitted_text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::coach::{assemble_prompt, CoachPromptContext};
    use crate::coach::{format_coach_error, CoachMode};
    use crate::settings::CoachEngine;

    #[cfg(unix)]
    fn sample_prompt(mode: CoachMode) -> AssembledPrompt {
        assemble_prompt(&CoachPromptContext {
            mode,
            question: "why does rect fail?".to_string(),
            sketch_source:
                "use hipparchia::prelude::*;\nfn draw() { background(0); }\nsketch!(fn draw);\n"
                    .to_string(),
            diagnostics: Vec::new(),
            focused_diagnostic: None,
            history: Vec::new(),
        })
    }

    fn make_dummy_file(path: &Path, executable: bool) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(path, "#!/bin/sh\necho ok\n").expect("write dummy file");
        #[cfg(unix)]
        if executable {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod +x");
        }
        #[cfg(not(unix))]
        let _ = executable;
    }

    #[cfg(unix)]
    fn write_stub_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write stub script");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod stub");
        path
    }

    #[cfg(unix)]
    fn pid_alive(pid: libc::pid_t) -> bool {
        if pid <= 0 {
            return false;
        }
        let rc = unsafe { libc::kill(pid, 0) };
        if rc == 0 {
            return true;
        }
        std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }

    #[cfg(unix)]
    fn wait_for_pid_file(path: &Path, timeout: Duration) -> libc::pid_t {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Ok(contents) = fs::read_to_string(path) {
                if let Ok(pid) = contents.trim().parse::<libc::pid_t>() {
                    if pid > 0 {
                        return pid;
                    }
                }
            }
            thread::sleep(Duration::from_millis(15));
        }
        panic!("timed out waiting for pid file {}", path.display());
    }

    #[test]
    fn discovery_priority_order_override_then_path_then_known_dirs_then_login_shell() {
        let temp = tempfile::tempdir().expect("tempdir");
        let home = temp.path().join("home");
        let override_bin = temp.path().join("custom/claude");
        let path_dir = temp.path().join("env_path");
        let known_dir = home.join(".local/bin");
        let shell_dir = temp.path().join("shell_path");

        make_dummy_file(&override_bin, true);
        make_dummy_file(&path_dir.join("claude"), true);
        make_dummy_file(&known_dir.join("claude"), true);
        make_dummy_file(&shell_dir.join("claude"), true);

        let base_env = DiscoveryEnv {
            explicit_override: Some(override_bin.clone()),
            env_path: Some(path_dir.as_os_str().to_os_string()),
            login_shell_path: Some(shell_dir.as_os_str().to_os_string()),
            home_dir: Some(home.clone()),
            local_app_data: None,
            app_data: None,
            is_windows: false,
            is_macos: true,
            is_linux: false,
        };

        // 1. Explicit override wins
        let loc1 =
            discover_cli_binary_with_env(CliAgentTool::Claude, &base_env).expect("override found");
        assert_eq!(loc1.source, CliDiscoverySource::ExplicitOverride);
        assert_eq!(loc1.path, override_bin);

        // 2. Process PATH wins over known install dirs
        let mut env2 = base_env.clone();
        env2.explicit_override = None;
        let loc2 = discover_cli_binary_with_env(CliAgentTool::Claude, &env2).expect("PATH found");
        assert_eq!(loc2.source, CliDiscoverySource::EnvPath);
        assert_eq!(loc2.path, path_dir.join("claude"));

        // 3. Known user install dirs win over login-shell PATH
        let mut env3 = env2.clone();
        env3.env_path = Some(OsString::new());
        let loc3 =
            discover_cli_binary_with_env(CliAgentTool::Claude, &env3).expect("known dir found");
        assert_eq!(loc3.source, CliDiscoverySource::KnownInstallDir);
        assert_eq!(loc3.path, known_dir.join("claude"));

        // 4. Login-shell PATH catches binaries not in minimal GUI PATH or known dirs
        let env4 = env3.clone();
        fs::remove_file(known_dir.join("claude")).expect("remove known bin");
        let loc4 =
            discover_cli_binary_with_env(CliAgentTool::Claude, &env4).expect("shell PATH found");
        assert_eq!(loc4.source, CliDiscoverySource::LoginShellPath);
        assert_eq!(loc4.path, shell_dir.join("claude"));

        // 5. Missing everywhere returns None
        let mut env5 = env4;
        env5.login_shell_path = None;
        assert!(discover_cli_binary_with_env(CliAgentTool::Claude, &env5).is_none());
    }

    #[test]
    fn discovery_finds_nvm_latest_semver_and_windows_cmd_shims() {
        let temp = tempfile::tempdir().expect("tempdir");
        let home = temp.path().join("home");
        make_dummy_file(&home.join(".nvm/versions/node/v18.19.0/bin/opencode"), true);
        make_dummy_file(&home.join(".nvm/versions/node/v22.5.1/bin/opencode"), true);
        make_dummy_file(&home.join(".nvm/versions/node/v20.11.0/bin/opencode"), true);

        let unix_env = DiscoveryEnv {
            explicit_override: None,
            env_path: None,
            login_shell_path: None,
            home_dir: Some(home.clone()),
            local_app_data: None,
            app_data: None,
            is_windows: false,
            is_macos: true,
            is_linux: false,
        };
        let found = discover_cli_binary_with_env(CliAgentTool::OpenCode, &unix_env)
            .expect("nvm opencode found");
        assert_eq!(found.source, CliDiscoverySource::KnownInstallDir);
        assert_eq!(
            found.path,
            home.join(".nvm/versions/node/v22.5.1/bin/opencode")
        );

        // Simulated Windows discovery prefers .exe over .cmd and finds npm .cmd shims.
        let win_home = temp.path().join("win_home");
        let app_data = temp.path().join("win_roaming");
        let npm_cmd = app_data.join("npm/vibe.cmd");
        make_dummy_file(&npm_cmd, false);

        let win_env = DiscoveryEnv {
            explicit_override: None,
            env_path: None,
            login_shell_path: None,
            home_dir: Some(win_home.clone()),
            local_app_data: Some(temp.path().join("win_local")),
            app_data: Some(app_data),
            is_windows: true,
            is_macos: false,
            is_linux: false,
        };
        let found_cmd = discover_cli_binary_with_env(CliAgentTool::MistralVibe, &win_env)
            .expect("windows npm .cmd found");
        assert_eq!(found_cmd.path, npm_cmd);

        let local_exe = win_home.join(".local/bin/vibe.exe");
        make_dummy_file(&local_exe, false);
        let found_exe = discover_cli_binary_with_env(CliAgentTool::MistralVibe, &win_env)
            .expect("windows .local/bin .exe wins");
        assert_eq!(found_exe.path, local_exe);
    }

    #[test]
    fn claude_stream_parser_handles_partial_complete_unknown_keys_and_rate_limits() {
        let mut state = ClaudeStreamState::new(CoachMode::Hint);
        let mut chunks = Vec::new();
        let lines = [
            r#"{"type":"system","subtype":"init","unknown_future_key":{"nested":123}}"#,
            r#"{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hidden"}},"extra":true}"#,
            r#"{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Use "}},"extra_key":42}"#,
            r#"{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"10.0 instead of 10."}}}"#,
            // Complete assistant message after partial deltas must NOT duplicate emitted text.
            r#"{"type":"assistant","message":{"content":[{"type":"text","text":"Use 10.0 instead of 10."}]}}"#,
            // Normal allowed rate_limit_event must NOT be treated as an error.
            r#"{"type":"rate_limit_event","rate_limit_info":{"status":"allowed","resetsAt":999999}}"#,
            r#"{"type":"result","subtype":"success","is_error":false,"result":"Use 10.0 instead of 10.","brand_new_field":"ignored"}"#,
        ];
        for line in lines {
            parse_claude_stream_line(line, &mut state, &mut |c| chunks.push(c.to_string()));
        }
        let final_text = state.finalize(&mut |c| chunks.push(c.to_string()));
        assert_eq!(final_text, "Use 10.0 instead of 10.");
        assert_eq!(chunks, vec!["Use ", "10.0 instead of 10."]);
        assert!(state.rate_limited_message.is_none());
        assert!(state.error_message.is_none());

        // Complete-only stream (no partial deltas) falls back to assistant/result text once.
        let mut complete_state = ClaudeStreamState::new(CoachMode::Explain);
        let mut complete_chunks = Vec::new();
        parse_claude_stream_line(
            r#"{"type":"assistant","message":{"content":[{"type":"text","text":"Complete reply."}],"unknown":1}}"#,
            &mut complete_state,
            &mut |c| complete_chunks.push(c.to_string()),
        );
        let complete_text = complete_state.finalize(&mut |c| complete_chunks.push(c.to_string()));
        assert_eq!(complete_text, "Complete reply.");
        assert_eq!(complete_chunks, vec!["Complete reply."]);

        // Rejected rate_limit_event is captured.
        let mut rl_state = ClaudeStreamState::new(CoachMode::Ask);
        parse_claude_stream_line(
            r#"{"type":"rate_limit_event","rate_limit_info":{"status":"rejected","overageDisabledReason":"limit_reached"}}"#,
            &mut rl_state,
            &mut |_| {},
        );
        assert!(rl_state.rate_limited_message.is_some());
    }

    #[test]
    fn mistral_vibe_stream_parser_handles_messages_blocks_and_unknown_keys() {
        let mut state = VibeStreamState::new(CoachMode::Ask);
        let mut chunks = Vec::new();
        let lines = [
            r#"{"role":"system","content":"ignored system","unknown_key":1}"#,
            r#"{"role":"user","content":"ignored user"}"#,
            r#"{"role":"assistant","content":"Try float literals ","extra":{"a":1}}"#,
            r#"{"role":"assistant","content":[{"type":"text","text":"like 10.0."}]}"#,
            r#"{"role":"tool","content":"ignored tool"}"#,
        ];
        for line in lines {
            parse_mistral_vibe_stream_line(line, &mut state, &mut |c| chunks.push(c.to_string()));
        }
        assert_eq!(state.emitted_text, "Try float literals like 10.0.");
        assert_eq!(chunks, vec!["Try float literals ", "like 10.0."]);
        assert!(state.error_message.is_none());
    }

    #[test]
    fn acp_update_extractor_ignores_thoughts_and_unknown_keys() {
        let msg: Value = serde_json::from_str(
            r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s1","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"hello"},"futureKey":true}}}"#,
        )
        .unwrap();
        assert_eq!(extract_acp_update_text(&msg).as_deref(), Some("hello"));

        let thought: Value = serde_json::from_str(
            r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s1","update":{"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"secret"}}}}"#,
        )
        .unwrap();
        assert!(extract_acp_update_text(&thought).is_none());
    }

    #[test]
    fn opt_in_notices_are_tool_specific_and_mistral_marked_untested() {
        let claude = cli_cloud_opt_in_notice(CliAgentTool::Claude, None);
        assert!(claude.bullets.iter().any(|b| b.contains("Anthropic")));
        assert!(claude.untested_note.is_none());

        let oc_local = cli_cloud_opt_in_notice(CliAgentTool::OpenCode, Some("ollama/qwen3:8b"));
        assert!(oc_local
            .bullets
            .iter()
            .any(|b| b.contains("stays on your machine") || b.contains("stay on your machine")));

        let oc_free = cli_cloud_opt_in_notice(CliAgentTool::OpenCode, Some("opencode/big-pickle"));
        assert!(oc_free.bullets.iter().any(|b| b.contains("retain data")));

        let vibe = cli_cloud_opt_in_notice(CliAgentTool::MistralVibe, None);
        assert!(vibe.untested_note.is_some_and(|n| n.contains("untested")));
        assert!(cli_tool_help_note(CliAgentTool::MistralVibe).contains("untested"));
    }

    #[test]
    fn format_coach_error_maps_cli_error_categories() {
        let not_found = format_coach_error(
            &CliAgentError::NotInstalled {
                tool: CliAgentTool::Claude,
                detail: "missing".to_string(),
            }
            .to_string(),
            CoachEngine::CliAgent,
        );
        assert!(not_found.summary.contains("[BROWSE]"));

        let not_signed_in = format_coach_error(
            &CliAgentError::NotLoggedIn {
                tool: CliAgentTool::Claude,
                command_hint: cli_login_hint(CliAgentTool::Claude).to_string(),
                detail: "loggedIn=false".to_string(),
            }
            .to_string(),
            CoachEngine::CliAgent,
        );
        assert!(not_signed_in.summary.contains("claude auth login"));

        let rate = format_coach_error(
            &CliAgentError::RateLimited {
                tool: CliAgentTool::OpenCode,
                detail: "HTTP 429".to_string(),
            }
            .to_string(),
            CoachEngine::CliAgent,
        );
        assert!(rate.summary.contains("rate or usage limit"));

        let timeout = format_coach_error(
            &CliAgentError::Timeout {
                tool: CliAgentTool::MistralVibe,
                phase: CliTimeoutPhase::Startup,
                detail: String::new(),
            }
            .to_string(),
            CoachEngine::CliAgent,
        );
        assert!(timeout.summary.contains("timed out"));
    }

    #[cfg(unix)]
    #[test]
    fn opt_in_gate_prevents_spawning_stub_before_confirmation() {
        let temp = tempfile::tempdir().expect("tempdir");
        let sentinel = temp.path().join("spawned.marker");
        let stub = write_stub_script(
            temp.path(),
            "claude",
            &format!("touch '{}'\necho ok", sentinel.display()),
        );
        let prompt = sample_prompt(CoachMode::Hint);
        let cancel = Arc::new(AtomicBool::new(false));
        let req = CliTurnRequest {
            binary: &stub,
            model: None,
            prompt: &prompt,
            conversation_key: "test",
            timeouts: CliTimeouts::default(),
            extra_path: None,
            agent: None,
        };
        let err = run_cli_coach_turn_guarded(false, &ClaudeBackend, &req, &cancel, &mut |_| {})
            .expect_err("must reject without opt-in");
        assert_eq!(err, CliAgentError::OptInRequired);
        assert!(
            !sentinel.exists(),
            "stub binary must never be spawned before cloud opt-in"
        );
    }

    #[cfg(unix)]
    #[test]
    fn claude_stub_streams_deltas_verifies_flags_and_probes_auth() {
        let temp = tempfile::tempdir().expect("tempdir");
        let args_log = temp.path().join("args.txt");
        let stdin_log = temp.path().join("stdin.txt");
        let auth_flag = temp.path().join("logged_in");

        let stub = write_stub_script(
            temp.path(),
            "claude",
            &format!(
                r#"
if [ "$1" = "--version" ]; then
  echo "2.1.340 (Claude Code Stub)"
  exit 0
fi
if [ "$1" = "auth" ] && [ "$2" = "status" ]; then
  if [ -f "{auth_flag}" ]; then
    echo '{{"loggedIn":true,"authMethod":"claude.ai","subscriptionType":"pro"}}'
  else
    echo '{{"loggedIn":false}}'
  fi
  exit 0
fi
printf '%s\n' "$@" > "{args_log}"
cat > "{stdin_log}"
echo '{{"type":"system","subtype":"init","unknown_field":true}}'
echo '{{"type":"stream_event","event":{{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"Float "}}}}}}'
echo '{{"type":"stream_event","event":{{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"10.0 works."}}}}}}'
echo '{{"type":"assistant","message":{{"content":[{{"type":"text","text":"Float 10.0 works."}}]}}}}'
echo '{{"type":"rate_limit_event","rate_limit_info":{{"status":"allowed"}}}}'
echo '{{"type":"result","subtype":"success","is_error":false,"result":"Float 10.0 works."}}'
"#,
                auth_flag = auth_flag.display(),
                args_log = args_log.display(),
                stdin_log = stdin_log.display(),
            ),
        );

        // Probe when not logged in (note: skip env check by verifying loggedIn=false path unless ANTHROPIC_API_KEY is set).
        let env_unauth = DiscoveryEnv {
            explicit_override: Some(stub.clone()),
            env_path: None,
            login_shell_path: None,
            home_dir: None,
            local_app_data: None,
            app_data: None,
            is_windows: false,
            is_macos: true,
            is_linux: false,
        };
        let probe_unauth =
            probe_cli_tool_with_env(CliAgentTool::Claude, &env_unauth, Duration::from_secs(5));
        assert_eq!(
            probe_unauth.version.as_deref(),
            Some("2.1.340 (Claude Code Stub)")
        );
        if std::env::var("ANTHROPIC_API_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .is_none()
        {
            assert!(matches!(
                probe_unauth.state,
                CliProbeState::NotLoggedIn { .. }
            ));
        }

        // Probe when logged in.
        fs::write(&auth_flag, "1").expect("set logged_in");
        let probe_ok =
            probe_cli_tool_with_env(CliAgentTool::Claude, &env_unauth, Duration::from_secs(5));
        assert_eq!(probe_ok.state, CliProbeState::Ready);
        assert_eq!(probe_ok.auth_summary.as_deref(), Some("claude.ai (pro)"));

        // Run streaming turn and check flags + stdin.
        let prompt = sample_prompt(CoachMode::Hint);
        let cancel = Arc::new(AtomicBool::new(false));
        let req = CliTurnRequest {
            binary: &stub,
            model: Some("haiku"),
            prompt: &prompt,
            conversation_key: "sketch-1",
            timeouts: CliTimeouts::default(),
            extra_path: None,
            agent: None,
        };
        let mut chunks = Vec::new();
        let full = run_cli_coach_turn_guarded(true, &ClaudeBackend, &req, &cancel, &mut |c| {
            chunks.push(c.to_string())
        })
        .expect("claude turn succeeds");
        assert_eq!(full, "Float 10.0 works.");
        assert_eq!(chunks, vec!["Float ", "10.0 works."]);

        let logged_args = fs::read_to_string(&args_log).expect("read args");
        assert!(logged_args.contains("--output-format\nstream-json"));
        assert!(logged_args.contains("--tools\n\n"));
        assert!(logged_args.contains("--safe-mode"));
        assert!(logged_args.contains("--no-session-persistence"));
        assert!(logged_args.contains("--system-prompt"));
        assert!(logged_args.contains("--model\nhaiku"));

        let logged_stdin = fs::read_to_string(&stdin_log).expect("read stdin");
        assert!(logged_stdin.contains("why does rect fail?"));
    }

    #[cfg(unix)]
    #[test]
    fn opencode_acp_stub_streams_denies_permissions_and_reuses_session() {
        let temp = tempfile::tempdir().expect("tempdir");
        let new_count_file = temp.path().join("session_new_count");
        let perm_reply_file = temp.path().join("perm_reply.json");
        let cfg_dump = temp.path().join("opencode_cfg.json");

        let stub = write_stub_script(
            temp.path(),
            "opencode",
            &format!(
                r#"
if [ "$1" = "--version" ]; then
  echo "opencode v2.4.5-stub"
  exit 0
fi
if [ "$1" = "models" ]; then
  echo "ollama/qwen3:8b"
  echo "opencode/big-pickle"
  exit 0
fi
if [ "$1" = "acp" ]; then
  printf '%s' "$OPENCODE_CONFIG_CONTENT" > "{cfg_dump}"
  exec python3 -u -c '
import sys, json, pathlib
new_count_path = pathlib.Path("{new_count}")
perm_path = pathlib.Path("{perm_reply}")
count = 0
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    rid = msg.get("id")
    if method == "initialize":
        print(json.dumps({{"jsonrpc":"2.0","id":rid,"result":{{"protocolVersion":1,"agentCapabilities":{{}}}}}}), flush=True)
    elif method == "session/new":
        count += 1
        new_count_path.write_text(str(count))
        print(json.dumps({{"jsonrpc":"2.0","id":rid,"result":{{"sessionId":"ses_stub_1"}}}}), flush=True)
    elif method == "session/prompt":
        # Ask for permission first to verify client rejects it in read-only mode.
        print(json.dumps({{"jsonrpc":"2.0","id":99,"method":"session/request_permission","params":{{"tool":"bash"}}}}), flush=True)
        reply_line = sys.stdin.readline().strip()
        perm_path.write_text(reply_line)
        print(json.dumps({{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"ses_stub_1","update":{{"sessionUpdate":"agent_thought_chunk","content":{{"type":"text","text":"thinking"}}}}}}}}), flush=True)
        print(json.dumps({{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"ses_stub_1","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Turn "}},"extra":1}}}}}}), flush=True)
        print(json.dumps({{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"ses_stub_1","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":f"ok {{rid}}"}}}}}}}}), flush=True)
        print(json.dumps({{"jsonrpc":"2.0","id":rid,"result":{{"stopReason":"end_turn"}}}}), flush=True)
'
fi
"#,
                cfg_dump = cfg_dump.display(),
                new_count = new_count_file.display(),
                perm_reply = perm_reply_file.display(),
            ),
        );

        let env = DiscoveryEnv {
            explicit_override: Some(stub.clone()),
            env_path: None,
            login_shell_path: None,
            home_dir: None,
            local_app_data: None,
            app_data: None,
            is_windows: false,
            is_macos: true,
            is_linux: false,
        };
        let probe = probe_cli_tool_with_env(CliAgentTool::OpenCode, &env, Duration::from_secs(5));
        assert_eq!(probe.state, CliProbeState::Ready);
        assert_eq!(
            probe.available_models,
            vec!["ollama/qwen3:8b", "opencode/big-pickle"]
        );

        let shared = new_shared_opencode_session();
        let backend = OpenCodeBackend::new(Arc::clone(&shared));
        let prompt = sample_prompt(CoachMode::Ask);
        let cancel = Arc::new(AtomicBool::new(false));
        let req = CliTurnRequest {
            binary: &stub,
            model: Some("ollama/qwen3:8b"),
            prompt: &prompt,
            conversation_key: "sketch-a",
            timeouts: CliTimeouts::default(),
            extra_path: None,
            agent: None,
        };

        let mut chunks1 = Vec::new();
        let r1 = run_cli_coach_turn_guarded(true, &backend, &req, &cancel, &mut |c| {
            chunks1.push(c.to_string())
        })
        .expect("turn 1 ok");
        assert_eq!(r1, "Turn ok 3");
        assert_eq!(chunks1, vec!["Turn ", "ok 3"]);

        // Second turn in the same conversation reuses the ACP session (session/new called once).
        let r2 = run_cli_coach_turn_guarded(true, &backend, &req, &cancel, &mut |_| {})
            .expect("turn 2 ok");
        assert_eq!(r2, "Turn ok 4");
        assert_eq!(fs::read_to_string(&new_count_file).unwrap().trim(), "1");

        // Verify permission denial reply and OPENCODE_CONFIG_CONTENT deny rule + model.
        let perm_reply: Value =
            serde_json::from_str(&fs::read_to_string(&perm_reply_file).unwrap()).unwrap();
        assert_eq!(
            perm_reply["result"]["outcome"]["outcome"].as_str(),
            Some("cancelled")
        );
        let cfg_val: Value = serde_json::from_str(&fs::read_to_string(&cfg_dump).unwrap()).unwrap();
        assert_eq!(cfg_val["permission"]["*"].as_str(), Some("deny"));
        assert_eq!(cfg_val["model"].as_str(), Some("ollama/qwen3:8b"));

        reset_opencode_session(&shared);
    }

    #[cfg(unix)]
    #[test]
    fn opencode_acp_stub_reports_rate_limit_429() {
        let temp = tempfile::tempdir().expect("tempdir");
        let stub = write_stub_script(
            temp.path(),
            "opencode",
            r#"
exec python3 -u -c '
import sys, json
for line in sys.stdin:
    msg = json.loads(line)
    m = msg.get("method")
    rid = msg.get("id")
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":rid,"result":{"protocolVersion":1}}), flush=True)
    elif m == "session/new":
        print(json.dumps({"jsonrpc":"2.0","id":rid,"result":{"sessionId":"ses_rl"}}), flush=True)
    elif m == "session/prompt":
        print(json.dumps({"jsonrpc":"2.0","id":rid,"error":{"code":-32603,"message":"Free usage limit reached","data":{"status":429}}}), flush=True)
'
"#,
        );

        let backend = OpenCodeBackend::new(new_shared_opencode_session());
        let prompt = sample_prompt(CoachMode::Hint);
        let cancel = Arc::new(AtomicBool::new(false));
        let req = CliTurnRequest {
            binary: &stub,
            model: None,
            prompt: &prompt,
            conversation_key: "rl",
            timeouts: CliTimeouts::default(),
            extra_path: None,
            agent: None,
        };
        let err = run_cli_coach_turn_guarded(true, &backend, &req, &cancel, &mut |_| {})
            .expect_err("must report rate limit");
        assert!(matches!(
            err,
            CliAgentError::RateLimited {
                tool: CliAgentTool::OpenCode,
                ..
            }
        ));
    }

    #[cfg(unix)]
    #[test]
    fn mistral_vibe_stub_disables_tools_and_streams_ndjson() {
        let temp = tempfile::tempdir().expect("tempdir");
        let args_log = temp.path().join("vibe_args.txt");
        let stdin_log = temp.path().join("vibe_stdin.txt");
        let stub = write_stub_script(
            temp.path(),
            "vibe",
            &format!(
                r#"
if [ "$1" = "--version" ]; then
  echo "mistral-vibe 2.0.0-stub"
  exit 0
fi
printf '%s\n' "$@" > "{args_log}"
cat > "{stdin_log}"
echo '{{"role":"user","content":"prompt echo"}}'
echo '{{"role":"assistant","content":"Check line 6: ","future_key":123}}'
echo '{{"role":"assistant","content":[{{"type":"text","text":"use 10.0."}}]}}'
"#,
                args_log = args_log.display(),
                stdin_log = stdin_log.display(),
            ),
        );

        let prompt = sample_prompt(CoachMode::Explain);
        let cancel = Arc::new(AtomicBool::new(false));
        let req = CliTurnRequest {
            binary: &stub,
            model: Some("devstral-2"),
            prompt: &prompt,
            conversation_key: "vibe-1",
            timeouts: CliTimeouts::default(),
            extra_path: None,
            agent: None,
        };

        let mut chunks = Vec::new();
        let text = run_cli_coach_turn_guarded(true, &MistralVibeBackend, &req, &cancel, &mut |c| {
            chunks.push(c.to_string())
        })
        .expect("vibe stub succeeds");
        assert_eq!(text, "Check line 6: use 10.0.");
        assert_eq!(chunks, vec!["Check line 6: ", "use 10.0."]);

        let logged_args = fs::read_to_string(&args_log).expect("read args");
        assert!(logged_args.contains("--output\nstreaming"));
        assert!(logged_args.contains("--disabled-tools\n*"));
        assert!(logged_args.contains("--max-turns\n1"));
        assert!(logged_args.contains("--model\ndevstral-2"));
        assert!(logged_args.trim_end().ends_with("-p"));
        assert!(!logged_args.contains("--auto-approve"));

        let logged_stdin = fs::read_to_string(&stdin_log).expect("read stdin");
        assert!(logged_stdin.contains("why does rect fail?"));
    }

    #[cfg(unix)]
    #[test]
    fn cancel_kills_stub_grandchild_process_tree() {
        let temp = tempfile::tempdir().expect("tempdir");
        let pid_file = temp.path().join("grandchild.pid");
        let stub = write_stub_script(
            temp.path(),
            "claude",
            &format!(
                r#"
sleep 60 &
echo $! > "{pid_file}"
echo '{{"type":"stream_event","event":{{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"working..."}}}}}}'
wait
"#,
                pid_file = pid_file.display(),
            ),
        );

        let prompt = sample_prompt(CoachMode::Ask);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_trigger = Arc::clone(&cancel);
        let pid_file_watch = pid_file.clone();

        let watcher = thread::spawn(move || {
            let gpid = wait_for_pid_file(&pid_file_watch, Duration::from_secs(3));
            assert!(pid_alive(gpid), "grandchild must be alive before cancel");
            cancel_trigger.store(true, Ordering::Relaxed);
            gpid
        });

        let req = CliTurnRequest {
            binary: &stub,
            model: None,
            prompt: &prompt,
            conversation_key: "cancel-test",
            timeouts: CliTimeouts::default(),
            extra_path: None,
            agent: None,
        };
        let err = run_cli_coach_turn_guarded(true, &ClaudeBackend, &req, &cancel, &mut |_| {})
            .expect_err("must cancel");
        assert_eq!(err, CliAgentError::Cancelled);

        let gpid = watcher.join().expect("watcher joined");
        assert!(
            !pid_alive(gpid),
            "grandchild {gpid} must be terminated when CLI turn is cancelled"
        );
    }

    #[cfg(unix)]
    #[test]
    fn startup_timeout_kills_hanging_stub_and_grandchild() {
        let temp = tempfile::tempdir().expect("tempdir");
        let pid_file = temp.path().join("timeout_grandchild.pid");
        let stub = write_stub_script(
            temp.path(),
            "claude",
            &format!(
                r#"
sleep 60 &
echo $! > "{pid_file}"
wait
"#,
                pid_file = pid_file.display(),
            ),
        );

        let prompt = sample_prompt(CoachMode::Ask);
        let cancel = Arc::new(AtomicBool::new(false));
        let req = CliTurnRequest {
            binary: &stub,
            model: None,
            prompt: &prompt,
            conversation_key: "timeout-test",
            timeouts: CliTimeouts {
                startup: Duration::from_millis(250),
                idle: Duration::from_secs(2),
                overall: Duration::from_secs(5),
            },
            extra_path: None,
            agent: None,
        };
        let err = run_cli_coach_turn_guarded(true, &ClaudeBackend, &req, &cancel, &mut |_| {})
            .expect_err("must time out");
        assert!(matches!(
            err,
            CliAgentError::Timeout {
                tool: CliAgentTool::Claude,
                phase: CliTimeoutPhase::Startup,
                ..
            }
        ));
        if let Ok(contents) = fs::read_to_string(&pid_file) {
            if let Ok(gpid) = contents.trim().parse::<libc::pid_t>() {
                assert!(
                    !pid_alive(gpid),
                    "grandchild {gpid} must be killed on timeout"
                );
            }
        }
    }

    #[test]
    fn split_colon_paths_preserves_windows_drive_letters() {
        assert_eq!(
            split_colon_paths_preserving_drive_letters("/usr/local/bin:/opt/homebrew/bin"),
            vec![
                PathBuf::from("/usr/local/bin"),
                PathBuf::from("/opt/homebrew/bin"),
            ]
        );
        assert_eq!(
            split_colon_paths_preserving_drive_letters(r"C:\Users\runner\env_path"),
            vec![PathBuf::from(r"C:\Users\runner\env_path")]
        );
        assert_eq!(
            split_colon_paths_preserving_drive_letters(r"C:\dir1:D:\dir2"),
            vec![PathBuf::from(r"C:\dir1"), PathBuf::from(r"D:\dir2")]
        );
    }

    #[test]
    fn probe_reports_not_installed_when_binary_missing() {
        let env = DiscoveryEnv {
            explicit_override: None,
            env_path: Some(OsString::new()),
            login_shell_path: None,
            home_dir: None,
            local_app_data: None,
            app_data: None,
            is_windows: false,
            is_macos: true,
            is_linux: false,
        };
        let out = probe_cli_tool_with_env(CliAgentTool::MistralVibe, &env, Duration::from_secs(1));
        assert_eq!(out.state, CliProbeState::NotInstalled);
        assert!(out.binary_path.is_none());
    }

    // -----------------------------------------------------------------------
    // Agent edit mode (phase 2)
    // -----------------------------------------------------------------------

    fn sample_agent_launch() -> AgentLaunch {
        AgentLaunch::new(
            "http://127.0.0.1:4567/mcp".to_string(),
            "secret-token-abc".to_string(),
        )
    }

    fn arg_after<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
    }

    #[test]
    fn claude_agent_args_are_tool_free_and_only_use_hipparchia_mcp() {
        let cfg = Path::new("/tmp/hipparchia-agent-mcp-1-1.json");
        let args = build_claude_agent_args("SYSTEM", Some("sonnet"), cfg);
        // No built-in tools at all.
        assert_eq!(arg_after(&args, "--tools"), Some(""));
        // Only the MCP server in our temp config; user, project and local settings skipped.
        assert!(args.iter().any(|a| a == "--strict-mcp-config"));
        assert_eq!(
            arg_after(&args, "--mcp-config"),
            Some("/tmp/hipparchia-agent-mcp-1-1.json")
        );
        assert_eq!(arg_after(&args, "--setting-sources"), Some(""));
        assert_eq!(arg_after(&args, "--permission-prompts"), Some("none"));
        assert!(args.iter().any(|a| a == "--no-session-persistence"));
        assert!(args.iter().any(|a| a == "--disable-slash-commands"));
        assert_eq!(arg_after(&args, "--system-prompt"), Some("SYSTEM"));
        assert_eq!(arg_after(&args, "--model"), Some("sonnet"));
        // Exactly the five Hipparchia tools are pre-approved, nothing else.
        let allowed: Vec<&str> = arg_after(&args, "--allowedTools")
            .unwrap()
            .split(',')
            .collect();
        assert_eq!(
            allowed,
            vec![
                "mcp__hipparchia__read_sketch",
                "mcp__hipparchia__list_diagnostics",
                "mcp__hipparchia__lookup_hipparchia_docs",
                "mcp__hipparchia__compile_sketch",
                "mcp__hipparchia__propose_sketch_edit",
            ]
        );
        for forbidden in [
            "--dangerously-skip-permissions",
            "--allow-dangerously-skip-permissions",
            "--permission-mode",
            "--add-dir",
            "--resume",
            "--continue",
        ] {
            assert!(!args.iter().any(|a| a == forbidden), "{forbidden} present");
        }
        // The token never appears on the command line.
        assert!(!args.iter().any(|a| a.contains("secret-token-abc")));

        // The MCP config holds only Hipparchia's server with the bearer header.
        let cfg_json: Value =
            serde_json::from_str(&claude_agent_mcp_config_json(&sample_agent_launch())).unwrap();
        let servers = cfg_json["mcpServers"].as_object().unwrap();
        assert_eq!(servers.len(), 1);
        assert_eq!(servers["hipparchia"]["type"], "http");
        assert_eq!(servers["hipparchia"]["url"], "http://127.0.0.1:4567/mcp");
        assert_eq!(
            servers["hipparchia"]["headers"]["Authorization"],
            "Bearer secret-token-abc"
        );
        assert!(!format!("{:?}", sample_agent_launch()).contains("secret-token-abc"));
    }

    #[test]
    fn read_only_claude_args_are_unchanged_by_agent_mode() {
        let args = build_claude_args("SYSTEM", None);
        assert_eq!(arg_after(&args, "--tools"), Some(""));
        assert!(args.iter().any(|a| a == "--safe-mode"));
        assert!(!args
            .iter()
            .any(|a| a == "--mcp-config" || a == "--allowedTools"));
    }

    #[test]
    fn opencode_agent_config_denies_everything_but_hipparchia_tools() {
        let read_only: Value =
            serde_json::from_str(&build_opencode_config_json(None, false)).unwrap();
        assert_eq!(read_only["permission"], json!({ "*": "deny" }));
        assert_eq!(build_opencode_mcp_servers(None), json!([]));

        let agent: Value =
            serde_json::from_str(&build_opencode_config_json(Some("ollama/qwen3:8b"), true))
                .unwrap();
        let perm = agent["permission"].as_object().unwrap();
        assert_eq!(perm.len(), 2);
        assert_eq!(perm["*"], "deny");
        assert_eq!(perm["hipparchia_*"], "allow");
        // Last-match-wins: the deny-all rule must come before the Hipparchia allow rule.
        let keys: Vec<&String> = perm.keys().collect();
        assert_eq!(keys, vec!["*", "hipparchia_*"]);
        assert_eq!(agent["model"], "ollama/qwen3:8b");

        let servers = build_opencode_mcp_servers(Some(&sample_agent_launch()));
        assert_eq!(
            servers,
            json!([{
                "type": "http",
                "name": "hipparchia",
                "url": "http://127.0.0.1:4567/mcp",
                "headers": [{ "name": "Authorization", "value": "Bearer secret-token-abc" }]
            }])
        );
    }

    #[test]
    fn opencode_agent_permission_allows_only_hipparchia_tools() {
        let opts = json!([
            { "optionId": "allow-once", "kind": "allow_once", "name": "Allow" },
            { "optionId": "reject", "kind": "reject_once", "name": "Reject" }
        ]);
        let ask = |kind: &str, title: &str| {
            agent_permission_outcome(&json!({
                "sessionId": "s",
                "toolCall": { "toolCallId": "t", "kind": kind, "title": title },
                "options": opts
            }))
        };
        assert_eq!(
            ask("other", "hipparchia_compile_sketch"),
            json!({ "outcome": "selected", "optionId": "allow-once" })
        );
        assert_eq!(
            ask("other", "read_sketch"),
            json!({ "outcome": "selected", "optionId": "allow-once" })
        );
        for (kind, title) in [
            ("execute", "bash"),
            ("other", "bash"),
            ("edit", "hipparchia_propose_sketch_edit"),
            ("fetch", "webfetch"),
            ("other", "hipparchia_run_shell"),
            ("read", "read"),
        ] {
            assert_eq!(
                ask(kind, title),
                json!({ "outcome": "cancelled" }),
                "{kind} {title}"
            );
        }
    }

    #[test]
    fn only_claude_and_opencode_offer_agent_mode() {
        assert!(CliAgentTool::Claude.supports_agent_mode());
        assert!(CliAgentTool::OpenCode.supports_agent_mode());
        assert!(!CliAgentTool::MistralVibe.supports_agent_mode());
        for tool in [
            CliAgentTool::Claude,
            CliAgentTool::OpenCode,
            CliAgentTool::MistralVibe,
        ] {
            assert_eq!(
                backend_for_tool(tool, None).supports_agent_mode(),
                tool.supports_agent_mode()
            );
        }
    }

    #[test]
    fn mistral_vibe_agent_turn_is_refused_without_spawning() {
        use crate::coach_agent::{run_agent_edit_turn, AgentToolbox, McpLimits};
        // `sample_prompt` is unix-only; this test runs on every platform.
        let prompt = crate::coach::assemble_prompt(&crate::coach::CoachPromptContext {
            mode: CoachMode::Code,
            question: "make it bigger".to_string(),
            sketch_source: "fn draw() {}".to_string(),
            diagnostics: Vec::new(),
            focused_diagnostic: None,
            history: Vec::new(),
        });
        let cancel = Arc::new(AtomicBool::new(false));
        let missing = Path::new("/definitely/not/a/vibe/binary");
        let req = CliTurnRequest {
            binary: missing,
            model: None,
            prompt: &prompt,
            conversation_key: "vibe-agent",
            timeouts: CliTimeouts::default(),
            extra_path: None,
            agent: None,
        };
        let toolbox = AgentToolbox {
            sketch_title: "s".into(),
            sketch_source: "fn draw() {}".into(),
            unsaved: false,
            read_only_example: false,
            diagnostics: Vec::new(),
            compiler: Arc::new(|_: &str| crate::coach::CandidateCheck::ok()),
        };
        let err = run_agent_edit_turn(
            &MistralVibeBackend,
            &req,
            toolbox,
            McpLimits::default(),
            &cancel,
            &mut |_| {},
            Box::new(|_| {}),
        )
        .expect_err("vibe stays chat-only");
        assert!(err.to_string().contains("chat-only"), "{err}");
    }

    /// Stub `claude` that acts as an MCP client: reads `--mcp-config`, records its
    /// arguments, calls Hipparchia's tools over HTTP, then streams a short explanation.
    #[cfg(unix)]
    fn write_agent_claude_stub(dir: &Path, calls: &str, tail: &str) -> PathBuf {
        let args_dump = dir.join("args.txt");
        write_stub_script(
            dir,
            "claude",
            &format!(
                r#"
printf '%s\n' "$@" > "{args_dump}"
exec python3 -u -c '
import sys, json, urllib.request
args = sys.argv[1:]
cfg_path = args[args.index("--mcp-config") + 1]
open("{dir}/cfg_path.txt", "w").write(cfg_path)
srv = json.load(open(cfg_path))["mcpServers"]["hipparchia"]
def rpc(i, method, params):
    req = urllib.request.Request(srv["url"], data=json.dumps({{"jsonrpc":"2.0","id":i,"method":method,"params":params}}).encode(),
        headers=dict(srv["headers"], **{{"Content-Type":"application/json","Accept":"application/json, text/event-stream"}}))
    return json.load(urllib.request.urlopen(req, timeout=10))
rpc(1, "initialize", {{"protocolVersion":"2025-06-18","capabilities":{{}},"clientInfo":{{"name":"stub","version":"0"}}}})
results = []
{calls}
open("{dir}/results.json", "w").write(json.dumps(results))
{tail}
' "$@"
"#,
                args_dump = args_dump.display(),
                dir = dir.display(),
            ),
        )
    }

    #[cfg(unix)]
    fn stub_toolbox(source: &str) -> crate::coach_agent::AgentToolbox {
        crate::coach_agent::AgentToolbox {
            sketch_title: "waves".into(),
            sketch_source: source.into(),
            unsaved: true,
            read_only_example: false,
            diagnostics: Vec::new(),
            compiler: Arc::new(|src: &str| {
                if src.contains("BROKEN") {
                    crate::coach::CandidateCheck::failed("error[E0425]: cannot find value")
                } else {
                    crate::coach::CandidateCheck::ok()
                }
            }),
        }
    }

    #[cfg(unix)]
    #[test]
    fn agent_turn_with_stub_claude_stages_edit_and_cleans_up() {
        use crate::coach_agent::{run_agent_edit_turn, AgentToolActivity, McpLimits};
        let temp = tempfile::tempdir().expect("tempdir");
        let stub = write_agent_claude_stub(
            temp.path(),
            r#"
results.append(rpc(2, "tools/call", {"name":"read_sketch","arguments":{}}))
results.append(rpc(3, "tools/call", {"name":"propose_sketch_edit","arguments":{"new_source":"BROKEN","summary":"first try"}}))
results.append(rpc(4, "tools/call", {"name":"propose_sketch_edit","arguments":{"new_source":"fn draw() { background(64); }","summary":"Lighter background"}}))
"#,
            r#"
print(json.dumps({"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"I made the background lighter."}}}), flush=True)
print(json.dumps({"type":"result","subtype":"success","is_error":False,"result":"I made the background lighter."}), flush=True)
"#,
        );

        let original = "fn draw() { background(0); }";
        let prompt = sample_prompt(CoachMode::Code);
        let cancel = Arc::new(AtomicBool::new(false));
        let req = CliTurnRequest {
            binary: &stub,
            model: None,
            prompt: &prompt,
            conversation_key: "agent-ok",
            timeouts: AGENT_CLI_TIMEOUTS,
            extra_path: None,
            agent: None,
        };
        let activity = Arc::new(Mutex::new(Vec::new()));
        let activity_c = Arc::clone(&activity);
        let mut streamed = String::new();
        let outcome = run_agent_edit_turn(
            &ClaudeBackend,
            &req,
            stub_toolbox(original),
            McpLimits::default(),
            &cancel,
            &mut |c| streamed.push_str(c),
            Box::new(move |a: AgentToolActivity| activity_c.lock().unwrap().push(a.line())),
        )
        .expect("agent turn ok");

        assert_eq!(outcome.explanation, "I made the background lighter.");
        assert_eq!(streamed, "I made the background lighter.");
        assert_eq!(outcome.tool_calls, 3);
        let staged = outcome.staged.expect("staged edit");
        assert_eq!(staged.source, "fn draw() { background(64); }");
        assert_eq!(staged.summary, "Lighter background");
        assert!(staged.check.builds);
        assert_eq!(
            *activity.lock().unwrap(),
            vec![
                "read the sketch",
                "proposed edit: does not build (1 error)",
                "proposed edit: builds",
            ]
        );

        // The agent saw the failing compile result so it could fix it.
        let results: Value =
            serde_json::from_str(&fs::read_to_string(temp.path().join("results.json")).unwrap())
                .unwrap();
        assert!(results[0]["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("1 | fn draw() { background(0); }"));
        assert_eq!(results[1]["result"]["structuredContent"]["builds"], false);
        assert_eq!(results[2]["result"]["structuredContent"]["builds"], true);

        // Launched tool-free with only Hipparchia's MCP server.
        let args = fs::read_to_string(temp.path().join("args.txt")).unwrap();
        let args: Vec<String> = args.lines().map(str::to_string).collect();
        assert_eq!(arg_after(&args, "--tools"), Some(""));
        assert!(args.iter().any(|a| a == "--strict-mcp-config"));
        assert!(!args.iter().any(|a| a == "--safe-mode"));

        // The temp MCP config (with the token) is gone and the server is stopped.
        let cfg_path = fs::read_to_string(temp.path().join("cfg_path.txt")).unwrap();
        assert!(
            !Path::new(&cfg_path).exists(),
            "temp MCP config must be removed"
        );
    }

    #[cfg(unix)]
    #[test]
    fn agent_turn_cancel_kills_tree_stops_server_and_removes_config() {
        use crate::coach_agent::{run_agent_edit_turn, McpLimits};
        let temp = tempfile::tempdir().expect("tempdir");
        let pid_file = temp.path().join("grandchild.pid");
        let url_file = temp.path().join("url.txt");
        let stub = write_agent_claude_stub(
            temp.path(),
            &format!(
                r#"
results.append(rpc(2, "tools/call", {{"name":"propose_sketch_edit","arguments":{{"new_source":"fn draw() {{}}","summary":"staged then cancelled"}}}}))
open("{url_file}", "w").write(srv["url"])
"#,
                url_file = url_file.display()
            ),
            &format!(
                r#"
import subprocess, time
p = subprocess.Popen(["sleep", "60"])
open("{pid_file}", "w").write(str(p.pid))
print(json.dumps({{"type":"stream_event","event":{{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"working..."}}}}}}), flush=True)
time.sleep(60)
"#,
                pid_file = pid_file.display()
            ),
        );

        let prompt = sample_prompt(CoachMode::Code);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_trigger = Arc::clone(&cancel);
        let pid_watch = pid_file.clone();
        let watcher = thread::spawn(move || {
            let gpid = wait_for_pid_file(&pid_watch, Duration::from_secs(10));
            assert!(pid_alive(gpid), "grandchild must be alive before cancel");
            cancel_trigger.store(true, Ordering::Relaxed);
            gpid
        });
        let req = CliTurnRequest {
            binary: &stub,
            model: None,
            prompt: &prompt,
            conversation_key: "agent-cancel",
            timeouts: AGENT_CLI_TIMEOUTS,
            extra_path: None,
            agent: None,
        };
        let err = run_agent_edit_turn(
            &ClaudeBackend,
            &req,
            stub_toolbox("fn draw() { background(0); }"),
            McpLimits::default(),
            &cancel,
            &mut |_| {},
            Box::new(|_| {}),
        )
        .expect_err("cancelled turn discards the staged edit");
        assert_eq!(err, CliAgentError::Cancelled);

        let gpid = watcher.join().expect("watcher");
        assert!(!pid_alive(gpid), "agent process tree must be killed");
        let cfg_path = fs::read_to_string(temp.path().join("cfg_path.txt")).unwrap();
        assert!(
            !Path::new(&cfg_path).exists(),
            "temp MCP config must be removed"
        );
        let url = fs::read_to_string(&url_file).unwrap();
        let addr = url
            .trim_start_matches("http://")
            .trim_end_matches("/mcp")
            .parse::<std::net::SocketAddr>()
            .unwrap();
        assert!(
            std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_err(),
            "MCP server must be stopped after cancel"
        );
    }

    #[cfg(unix)]
    #[test]
    fn opencode_agent_turn_passes_mcp_server_and_never_keeps_session() {
        use crate::coach_agent::{run_agent_edit_turn, McpLimits};
        let temp = tempfile::tempdir().expect("tempdir");
        let cfg_dump = temp.path().join("opencode_cfg.json");
        let new_dump = temp.path().join("session_new.json");
        let perm_dump = temp.path().join("perm_reply.json");
        let stub = write_stub_script(
            temp.path(),
            "opencode",
            &format!(
                r#"
printf '%s' "$OPENCODE_CONFIG_CONTENT" > "{cfg_dump}"
exec python3 -u -c '
import sys, json, urllib.request
srv = None
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    rid = msg.get("id")
    if method == "initialize":
        print(json.dumps({{"jsonrpc":"2.0","id":rid,"result":{{"protocolVersion":1,"agentCapabilities":{{"mcpCapabilities":{{"http":True}}}}}}}}), flush=True)
    elif method == "session/new":
        open("{new_dump}", "w").write(json.dumps(msg["params"]))
        srv = msg["params"]["mcpServers"][0]
        print(json.dumps({{"jsonrpc":"2.0","id":rid,"result":{{"sessionId":"ses_agent"}}}}), flush=True)
    elif method == "session/prompt":
        print(json.dumps({{"jsonrpc":"2.0","id":99,"method":"session/request_permission","params":{{"sessionId":"ses_agent","toolCall":{{"toolCallId":"t1","kind":"execute","title":"bash"}},"options":[{{"optionId":"ok","kind":"allow_once","name":"Allow"}}]}}}}), flush=True)
        open("{perm_dump}", "w").write(sys.stdin.readline().strip())
        headers = {{h["name"]: h["value"] for h in srv["headers"]}}
        headers["Content-Type"] = "application/json"
        body = {{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{{"name":"propose_sketch_edit","arguments":{{"new_source":"fn draw() {{ background(10); }}","summary":"Darker"}}}}}}
        urllib.request.urlopen(urllib.request.Request(srv["url"], data=json.dumps(body).encode(), headers=headers), timeout=10).read()
        print(json.dumps({{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"ses_agent","update":{{"sessionUpdate":"agent_message_chunk","content":{{"type":"text","text":"Darker background."}}}}}}}}), flush=True)
        print(json.dumps({{"jsonrpc":"2.0","id":rid,"result":{{"stopReason":"end_turn"}}}}), flush=True)
'
"#,
                cfg_dump = cfg_dump.display(),
                new_dump = new_dump.display(),
                perm_dump = perm_dump.display(),
            ),
        );

        let shared = new_shared_opencode_session();
        let backend = OpenCodeBackend::new(Arc::clone(&shared));
        let prompt = sample_prompt(CoachMode::Code);
        let cancel = Arc::new(AtomicBool::new(false));
        let req = CliTurnRequest {
            binary: &stub,
            model: None,
            prompt: &prompt,
            conversation_key: "agent-oc",
            timeouts: AGENT_CLI_TIMEOUTS,
            extra_path: None,
            agent: None,
        };
        let outcome = run_agent_edit_turn(
            &backend,
            &req,
            stub_toolbox("fn draw() { background(0); }"),
            McpLimits::default(),
            &cancel,
            &mut |_| {},
            Box::new(|_| {}),
        )
        .expect("opencode agent turn ok");
        assert_eq!(outcome.explanation, "Darker background.");
        assert_eq!(
            outcome.staged.expect("staged").source,
            "fn draw() { background(10); }"
        );

        let cfg: Value = serde_json::from_str(&fs::read_to_string(&cfg_dump).unwrap()).unwrap();
        assert_eq!(cfg["permission"]["*"], "deny");
        assert_eq!(cfg["permission"]["hipparchia_*"], "allow");
        let new_params: Value =
            serde_json::from_str(&fs::read_to_string(&new_dump).unwrap()).unwrap();
        let servers = new_params["mcpServers"].as_array().unwrap();
        assert_eq!(servers.len(), 1);
        assert_eq!(servers[0]["name"], "hipparchia");
        // A built-in tool permission request is refused.
        let perm: Value = serde_json::from_str(&fs::read_to_string(&perm_dump).unwrap()).unwrap();
        assert_eq!(perm["result"]["outcome"]["outcome"], "cancelled");
        // Agent sessions are never kept for reuse by read-only turns.
        assert!(shared.lock().unwrap().is_none());
    }
}
