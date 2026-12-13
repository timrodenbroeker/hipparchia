use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// AI Coach inference engine choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoachEngine {
    /// Bundled `llama-server` sidecar managed automatically by the editor.
    BuiltIn,
    /// User-managed OpenAI-compatible server (Ollama, LM Studio, llama-server).
    External,
    /// User-installed external CLI coding agent (Claude Code, OpenCode, Mistral Vibe).
    CliAgent,
}

impl CoachEngine {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BuiltIn => "builtin",
            Self::External => "external",
            Self::CliAgent => "cli",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "builtin" | "built-in" | "bundled" | "local" => Some(Self::BuiltIn),
            "external" | "own" | "server" | "custom" => Some(Self::External),
            "cli" | "cli-agent" | "cli_agent" | "agent" => Some(Self::CliAgent),
            _ => None,
        }
    }
}

/// Supported CLI coding agent tools for [`CoachEngine::CliAgent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CliAgentTool {
    #[default]
    Claude,
    OpenCode,
    MistralVibe,
}

impl CliAgentTool {
    pub const ALL: &'static [Self] = &[Self::Claude, Self::OpenCode, Self::MistralVibe];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::OpenCode => "opencode",
            Self::MistralVibe => "mistral-vibe",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "claude" | "claude-code" | "claude_code" => Some(Self::Claude),
            "opencode" | "open-code" | "open_code" => Some(Self::OpenCode),
            "mistral-vibe" | "mistral_vibe" | "mistral" | "vibe" => Some(Self::MistralVibe),
            _ => None,
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Claude => "Claude Code",
            Self::OpenCode => "OpenCode",
            Self::MistralVibe => "Mistral Vibe",
        }
    }

    pub const fn badge_label(self) -> &'static str {
        match self {
            Self::Claude => "CLAUDE",
            Self::OpenCode => "OPENCODE",
            Self::MistralVibe => "VIBE",
        }
    }

    pub const fn binary_name(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::OpenCode => "opencode",
            Self::MistralVibe => "vibe",
        }
    }

    /// Whether Hipparchia can run this tool in agent edit mode, meaning every built-in
    /// tool is disabled and only Hipparchia's own MCP tools are available.
    ///
    /// Mistral Vibe stays chat-only: its documentation only shows adding MCP servers
    /// through the user's own `config.toml`, which Hipparchia does not touch.
    pub const fn supports_agent_mode(self) -> bool {
        match self {
            Self::Claude | Self::OpenCode => true,
            Self::MistralVibe => false,
        }
    }
}

/// Plain-text persistent settings for the Hipparchia Editor.
///
/// Stored as a tiny `key=value` text file (`settings.txt`) so it can be read
/// or edited with any plain text editor.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct EditorSettings {
    /// User-chosen "My sketches" folder, remembered across sessions.
    pub my_sketches_dir: Option<PathBuf>,
    /// Last opened or saved user sketch file, remembered across sessions.
    pub last_open_file: Option<PathBuf>,
    /// Optional explicit theme override (`Some(true)` = dark, `Some(false)` = light,
    /// `None` = follow system preference).
    pub dark_mode: Option<bool>,
    /// Teacher/instructor switch (`ai=off`): hides the local AI Coach completely
    /// while keeping static API/WGSL autocomplete active.
    pub ai_disabled: bool,
    /// Whether the user has completed the one-time local AI Coach opt-in prompt.
    pub ai_opted_in: bool,
    /// Optional configured Coach engine (`builtin`, `external`, or `cli`).
    /// When `None`, defaults to `BuiltIn` if a bundled `llama-server` is present, else `External`.
    pub ai_engine: Option<CoachEngine>,
    /// Selected CLI agent tool when using [`CoachEngine::CliAgent`].
    pub ai_cli_tool: Option<CliAgentTool>,
    /// Optional model override passed to the selected CLI agent tool.
    pub ai_cli_model: Option<String>,
    /// Optional explicit path override for the selected CLI agent binary (from `[BROWSE]`).
    pub ai_cli_path: Option<PathBuf>,
    /// Explicit one-time cloud/external CLI agent opt-in confirmation (revocable in settings).
    pub ai_cli_cloud_opted_in: bool,
    /// CLI Agent `[AGENT]` toggle: CODE requests edit the sketch through Hipparchia's
    /// own tools and a reviewed diff. Off by default.
    pub ai_cli_agent_mode: bool,
    /// Optional configured built-in GGUF model ID (e.g. `qwen2.5-coder-1.5b`).
    pub ai_builtin_model: Option<String>,
    /// Whether experimental built-in Coach models (e.g. large / non-production license)
    /// are shown in the desktop model picker. Off by default.
    pub ai_experimental_models: bool,
    /// Optional configured OpenAI-compatible base URL (default `http://localhost:11434/v1`).
    pub ai_endpoint: Option<String>,
    /// Optional configured model name for "My own server" (default `qwen2.5-coder:1.5b`).
    pub ai_model: Option<String>,
    /// Non-loopback remote model server hosts confirmed by the user (one-time per host).
    pub ai_trusted_hosts: Vec<String>,
    /// Normalized remote host key (`host` or `host:port`) that optional Cloudflare Access
    /// service-token headers are bound to. Headers are never sent to any other host.
    pub ai_cf_access_host: Option<String>,
    /// Optional Cloudflare Access service-token Client ID (`CF-Access-Client-Id`).
    pub ai_cf_access_client_id: Option<String>,
    /// Optional Cloudflare Access service-token Client Secret (`CF-Access-Client-Secret`).
    pub ai_cf_access_client_secret: Option<String>,
    /// Optional explicit `-ngl` GPU layer offload for the built-in `llama-server`
    /// (`None` = full offload; lower values reduce GPU contention with animating sketches).
    pub ai_gpu_layers: Option<u32>,
    /// Cached max GPU memory (in MiB) reported by bundled `llama-server --list-devices`
    /// (`Some(0)` means detection ran and found no qualifying GPU or failed).
    pub ai_gpu_vram_mib: Option<u64>,
    /// App version (`CARGO_PKG_VERSION`) under which `ai_gpu_vram_mib` was probed.
    pub ai_gpu_vram_app_version: Option<String>,
    /// Off switch (`update_check=off`) disabling automatic background update checks.
    pub update_check_disabled: bool,
    /// Unix timestamp (seconds) of the last completed GitHub release update check.
    pub update_last_check: Option<u64>,
    /// Semver version string (without leading `v`) that the user chose to skip.
    pub update_skipped_version: Option<String>,
}

impl fmt::Debug for EditorSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EditorSettings")
            .field("my_sketches_dir", &self.my_sketches_dir)
            .field("last_open_file", &self.last_open_file)
            .field("dark_mode", &self.dark_mode)
            .field("ai_disabled", &self.ai_disabled)
            .field("ai_opted_in", &self.ai_opted_in)
            .field("ai_engine", &self.ai_engine)
            .field("ai_cli_tool", &self.ai_cli_tool)
            .field("ai_cli_model", &self.ai_cli_model)
            .field("ai_cli_path", &self.ai_cli_path)
            .field("ai_cli_cloud_opted_in", &self.ai_cli_cloud_opted_in)
            .field("ai_cli_agent_mode", &self.ai_cli_agent_mode)
            .field("ai_builtin_model", &self.ai_builtin_model)
            .field("ai_experimental_models", &self.ai_experimental_models)
            .field("ai_endpoint", &self.ai_endpoint)
            .field("ai_model", &self.ai_model)
            .field("ai_trusted_hosts", &self.ai_trusted_hosts)
            .field("ai_cf_access_host", &self.ai_cf_access_host)
            .field(
                "ai_cf_access_client_id",
                &self.ai_cf_access_client_id.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "ai_cf_access_client_secret",
                &self
                    .ai_cf_access_client_secret
                    .as_ref()
                    .map(|_| "[REDACTED]"),
            )
            .field("ai_gpu_layers", &self.ai_gpu_layers)
            .field("ai_gpu_vram_mib", &self.ai_gpu_vram_mib)
            .field("ai_gpu_vram_app_version", &self.ai_gpu_vram_app_version)
            .field("update_check_disabled", &self.update_check_disabled)
            .field("update_last_check", &self.update_last_check)
            .field("update_skipped_version", &self.update_skipped_version)
            .finish()
    }
}

impl EditorSettings {
    /// Returns the cached GPU VRAM detection result for `app_version`:
    /// - `None` if no probe has been cached for this app version yet.
    /// - `Some(Some(mib))` if a GPU with `mib > 0` MiB was cached for this app version.
    /// - `Some(None)` if detection ran for this app version and found no GPU / failed.
    pub fn cached_gpu_vram_mib(&self, app_version: &str) -> Option<Option<u64>> {
        if self.ai_gpu_vram_app_version.as_deref() != Some(app_version) {
            return None;
        }
        let mib = self.ai_gpu_vram_mib?;
        Some((mib > 0).then_some(mib))
    }

    /// Records a normalized remote server host key (`host` or `host:port`) as trusted.
    pub fn trust_remote_host(&mut self, host_key: &str) {
        let normalized = host_key.trim().to_ascii_lowercase();
        if normalized.is_empty() {
            return;
        }
        if !self.ai_trusted_hosts.iter().any(|h| h == &normalized) {
            self.ai_trusted_hosts.push(normalized);
            self.ai_trusted_hosts.sort();
            self.ai_trusted_hosts.dedup();
        }
    }

    /// Returns `true` when `host_key` has been confirmed previously in settings.
    pub fn is_remote_host_trusted(&self, host_key: &str) -> bool {
        let normalized = host_key.trim().to_ascii_lowercase();
        !normalized.is_empty() && self.ai_trusted_hosts.iter().any(|h| h == &normalized)
    }

    /// Default cross-platform settings file path:
    /// `<config_dir>/hipparchia-editor/settings.txt`.
    pub fn default_path() -> PathBuf {
        dirs::config_dir()
            .or_else(dirs::data_local_dir)
            .unwrap_or_else(std::env::temp_dir)
            .join("hipparchia-editor")
            .join("settings.txt")
    }

    /// Loads settings from the default plain-text path, falling back to defaults.
    pub fn load() -> Self {
        Self::load_from(&Self::default_path())
    }

    /// Parses plain `key=value` lines from `path`, ignoring blank lines and `#` comments.
    pub fn load_from(path: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(path) else {
            return Self::default();
        };
        Self::parse_text(&raw)
    }

    /// Saves settings to the default plain-text path.
    pub fn save(&self) -> io::Result<()> {
        self.save_to(&Self::default_path())
    }

    /// Writes settings as plain `key=value` text to `path`.
    pub fn save_to(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, self.to_text())?;
        #[cfg(unix)]
        if self
            .ai_cf_access_client_secret
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    pub fn parse_text(raw: &str) -> Self {
        let mut settings = Self::default();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((key, value)) = trimmed.split_once('=') else {
                continue;
            };
            let key = key.trim();
            let value = value.trim();
            match key {
                "my_sketches_dir" if !value.is_empty() => {
                    settings.my_sketches_dir = Some(PathBuf::from(value));
                }
                "last_open_file" if !value.is_empty() => {
                    settings.last_open_file = Some(PathBuf::from(value));
                }
                "theme" => match value {
                    "dark" => settings.dark_mode = Some(true),
                    "light" => settings.dark_mode = Some(false),
                    _ => {}
                },
                "ai" => match value.to_ascii_lowercase().as_str() {
                    "off" | "disabled" | "false" | "0" => settings.ai_disabled = true,
                    "on" | "enabled" | "true" | "1" => settings.ai_disabled = false,
                    _ => {}
                },
                "ai_opted_in" => {
                    settings.ai_opted_in = matches!(
                        value.to_ascii_lowercase().as_str(),
                        "true" | "1" | "yes" | "on"
                    );
                }
                "ai_engine" => {
                    settings.ai_engine = CoachEngine::parse(value);
                }
                "ai_cli_tool" => {
                    settings.ai_cli_tool = CliAgentTool::parse(value);
                }
                "ai_cli_model" if !value.is_empty() => {
                    settings.ai_cli_model = Some(value.to_string());
                }
                "ai_cli_path" if !value.is_empty() => {
                    settings.ai_cli_path = Some(PathBuf::from(value));
                }
                "ai_cli_cloud_opted_in" => {
                    settings.ai_cli_cloud_opted_in = matches!(
                        value.to_ascii_lowercase().as_str(),
                        "true" | "1" | "yes" | "on"
                    );
                }
                "ai_cli_agent_mode" => {
                    settings.ai_cli_agent_mode = matches!(
                        value.to_ascii_lowercase().as_str(),
                        "true" | "1" | "yes" | "on"
                    );
                }
                "ai_builtin_model" if !value.is_empty() => {
                    settings.ai_builtin_model = Some(value.to_string());
                }
                "ai_experimental_models" => {
                    settings.ai_experimental_models = matches!(
                        value.to_ascii_lowercase().as_str(),
                        "true" | "1" | "yes" | "on"
                    );
                }
                "ai_endpoint" if !value.is_empty() => {
                    settings.ai_endpoint = Some(value.to_string());
                }
                "ai_model" if !value.is_empty() => {
                    settings.ai_model = Some(value.to_string());
                }
                "ai_trusted_hosts" if !value.is_empty() => {
                    for part in value.split(',') {
                        settings.trust_remote_host(part);
                    }
                }
                "ai_cf_access_host" if !value.is_empty() => {
                    settings.ai_cf_access_host = Some(value.to_ascii_lowercase());
                }
                "ai_cf_access_client_id" if !value.is_empty() => {
                    settings.ai_cf_access_client_id = Some(value.to_string());
                }
                "ai_cf_access_client_secret" if !value.is_empty() => {
                    settings.ai_cf_access_client_secret = Some(value.to_string());
                }
                "ai_gpu_layers" => {
                    if let Ok(n) = value.parse::<u32>() {
                        settings.ai_gpu_layers = Some(n);
                    }
                }
                "ai_gpu_vram_mib" => {
                    if let Ok(n) = value.parse::<u64>() {
                        settings.ai_gpu_vram_mib = Some(n);
                    }
                }
                "ai_gpu_vram_app_version" if !value.is_empty() => {
                    settings.ai_gpu_vram_app_version = Some(value.to_string());
                }
                "update_check" => match value.to_ascii_lowercase().as_str() {
                    "off" | "disabled" | "false" | "0" => settings.update_check_disabled = true,
                    "on" | "enabled" | "true" | "1" => settings.update_check_disabled = false,
                    _ => {}
                },
                "update_last_check" => {
                    if let Ok(ts) = value.parse::<u64>() {
                        settings.update_last_check = Some(ts);
                    }
                }
                "update_skipped_version" if !value.is_empty() => {
                    settings.update_skipped_version =
                        Some(value.trim_start_matches(['v', 'V']).to_string());
                }
                _ => {}
            }
        }
        settings
    }

    pub fn to_text(&self) -> String {
        let mut out = String::from("# hipparchia-editor settings\n");
        if let Some(dir) = &self.my_sketches_dir {
            out.push_str(&format!("my_sketches_dir={}\n", dir.display()));
        }
        if let Some(path) = &self.last_open_file {
            out.push_str(&format!("last_open_file={}\n", path.display()));
        }
        if let Some(dark) = self.dark_mode {
            out.push_str(&format!("theme={}\n", if dark { "dark" } else { "light" }));
        }
        if self.ai_disabled {
            out.push_str("ai=off\n");
        }
        if self.ai_opted_in {
            out.push_str("ai_opted_in=true\n");
        }
        if let Some(engine) = self.ai_engine {
            out.push_str(&format!("ai_engine={}\n", engine.as_str()));
        }
        if let Some(tool) = self.ai_cli_tool {
            out.push_str(&format!("ai_cli_tool={}\n", tool.as_str()));
        }
        if let Some(model) = &self.ai_cli_model {
            if !model.trim().is_empty() {
                out.push_str(&format!("ai_cli_model={}\n", model.trim()));
            }
        }
        if let Some(path) = &self.ai_cli_path {
            if !path.as_os_str().is_empty() {
                out.push_str(&format!("ai_cli_path={}\n", path.display()));
            }
        }
        if self.ai_cli_cloud_opted_in {
            out.push_str("ai_cli_cloud_opted_in=true\n");
        }
        if self.ai_cli_agent_mode {
            out.push_str("ai_cli_agent_mode=true\n");
        }
        if let Some(model) = &self.ai_builtin_model {
            if !model.trim().is_empty() {
                out.push_str(&format!("ai_builtin_model={}\n", model.trim()));
            }
        }
        if self.ai_experimental_models {
            out.push_str("ai_experimental_models=true\n");
        }
        if let Some(endpoint) = &self.ai_endpoint {
            if !endpoint.trim().is_empty() {
                out.push_str(&format!("ai_endpoint={}\n", endpoint.trim()));
            }
        }
        if let Some(model) = &self.ai_model {
            if !model.trim().is_empty() {
                out.push_str(&format!("ai_model={}\n", model.trim()));
            }
        }
        if !self.ai_trusted_hosts.is_empty() {
            let mut clean: Vec<String> = self
                .ai_trusted_hosts
                .iter()
                .map(|h| h.trim().to_ascii_lowercase())
                .filter(|h| !h.is_empty())
                .collect();
            clean.sort();
            clean.dedup();
            if !clean.is_empty() {
                out.push_str(&format!("ai_trusted_hosts={}\n", clean.join(",")));
            }
        }
        if let Some(host) = &self.ai_cf_access_host {
            let clean = host.trim().to_ascii_lowercase();
            if !clean.is_empty() {
                out.push_str(&format!("ai_cf_access_host={clean}\n"));
            }
        }
        if let Some(id) = &self.ai_cf_access_client_id {
            if !id.trim().is_empty() {
                out.push_str(&format!("ai_cf_access_client_id={}\n", id.trim()));
            }
        }
        if let Some(secret) = &self.ai_cf_access_client_secret {
            if !secret.trim().is_empty() {
                out.push_str(&format!("ai_cf_access_client_secret={}\n", secret.trim()));
            }
        }
        if let Some(layers) = self.ai_gpu_layers {
            out.push_str(&format!("ai_gpu_layers={layers}\n"));
        }
        if let Some(vram) = self.ai_gpu_vram_mib {
            out.push_str(&format!("ai_gpu_vram_mib={vram}\n"));
        }
        if let Some(ver) = &self.ai_gpu_vram_app_version {
            if !ver.trim().is_empty() {
                out.push_str(&format!("ai_gpu_vram_app_version={}\n", ver.trim()));
            }
        }
        if self.update_check_disabled {
            out.push_str("update_check=off\n");
        }
        if let Some(ts) = self.update_last_check {
            out.push_str(&format!("update_last_check={ts}\n"));
        }
        if let Some(ver) = &self.update_skipped_version {
            let clean = ver.trim().trim_start_matches(['v', 'V']);
            if !clean.is_empty() {
                out.push_str(&format!("update_skipped_version={clean}\n"));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip_plain_text_on_disk() {
        let temp = tempfile::tempdir().expect("tempdir");
        let file = temp.path().join("nested").join("settings.txt");

        assert_eq!(EditorSettings::load_from(&file), EditorSettings::default());

        let original = EditorSettings {
            my_sketches_dir: Some(temp.path().join("my-sketches")),
            last_open_file: Some(temp.path().join("my-sketches").join("waves.rs")),
            dark_mode: Some(false),
            ai_disabled: true,
            ai_opted_in: true,
            ai_engine: Some(CoachEngine::CliAgent),
            ai_cli_tool: Some(CliAgentTool::OpenCode),
            ai_cli_model: Some("opencode/big-pickle".to_string()),
            ai_cli_path: Some(temp.path().join("bin").join("opencode")),
            ai_cli_cloud_opted_in: true,
            ai_cli_agent_mode: true,
            ai_builtin_model: Some("qwen2.5-coder-0.5b".to_string()),
            ai_experimental_models: true,
            ai_endpoint: Some("http://localhost:8080/v1".to_string()),
            ai_model: Some("llama3.2:1b".to_string()),
            ai_trusted_hosts: vec![
                "192.168.1.50:11434".to_string(),
                "ollama.example.com".to_string(),
            ],
            ai_cf_access_host: Some("ollama.example.com".to_string()),
            ai_cf_access_client_id: Some("client-id-123".to_string()),
            ai_cf_access_client_secret: Some("super-secret-xyz".to_string()),
            ai_gpu_layers: Some(16),
            ai_gpu_vram_mib: Some(32_579),
            ai_gpu_vram_app_version: Some("0.1.0".to_string()),
            update_check_disabled: true,
            update_last_check: Some(1_700_000_123),
            update_skipped_version: Some("0.2.0".to_string()),
        };
        original.save_to(&file).expect("save settings");

        let raw = fs::read_to_string(&file).expect("read plain text");
        assert!(raw.contains("my_sketches_dir="));
        assert!(raw.contains("last_open_file="));
        assert!(raw.contains("theme=light"));
        assert!(raw.contains("ai=off"));
        assert!(raw.contains("ai_engine=cli"));
        assert!(raw.contains("ai_cli_tool=opencode"));
        assert!(raw.contains("ai_cli_model=opencode/big-pickle"));
        assert!(raw.contains("ai_cli_path="));
        assert!(raw.contains("ai_cli_cloud_opted_in=true"));
        assert!(raw.contains("ai_cli_agent_mode=true"));
        assert!(raw.contains("ai_builtin_model=qwen2.5-coder-0.5b"));
        assert!(raw.contains("ai_experimental_models=true"));
        assert!(raw.contains("ai_endpoint=http://localhost:8080/v1"));
        assert!(raw.contains("ai_model=llama3.2:1b"));
        assert!(raw.contains("ai_trusted_hosts=192.168.1.50:11434,ollama.example.com"));
        assert!(raw.contains("ai_cf_access_host=ollama.example.com"));
        assert!(raw.contains("ai_cf_access_client_id=client-id-123"));
        assert!(raw.contains("ai_cf_access_client_secret=super-secret-xyz"));
        let debug_str = format!("{original:?}");
        assert!(!debug_str.contains("super-secret-xyz"));
        assert!(!debug_str.contains("client-id-123"));
        assert!(raw.contains("update_check=off"));
        assert!(raw.contains("update_last_check=1700000123"));
        assert!(raw.contains("update_skipped_version=0.2.0"));

        let loaded = EditorSettings::load_from(&file);
        assert_eq!(loaded, original);
        assert_eq!(loaded.cached_gpu_vram_mib("0.1.0"), Some(Some(32_579)));
        assert_eq!(loaded.cached_gpu_vram_mib("0.2.0"), None);
    }

    #[test]
    fn settings_ai_off_enables_teacher_switch() {
        let parsed = EditorSettings::parse_text("# workshop lock\nai=off\n");
        assert!(parsed.ai_disabled);
        let default = EditorSettings::parse_text("theme=dark\n");
        assert!(!default.ai_disabled);
        assert!(!default.ai_opted_in);
    }
}
