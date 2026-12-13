//! Monochrome `egui` UI for the opt-in AI Coach panel and first-time opt-in dialog.
//!
//! Supports three desktop engines:
//! - **Built-in local** (default when the bundled `llama-server` binary is present): downloads
//!   verified GGUF models into the local app data directory and manages `llama-server`
//!   automatically in the background on `127.0.0.1`.
//! - **My Server**: connects to a user-managed local or remote OpenAI-compatible
//!   endpoint (Ollama, LM Studio, or `llama-server`), with a one-time per-host notice
//!   for non-loopback servers and optional Cloudflare Access service-token headers.
//! - **CLI Agent**: runs the user's own unmodified installed CLI coding agent
//!   (`claude`, `opencode`, or `vibe`) in read-only mode behind an explicit one-time
//!   cloud/external opt-in notice. With the opt-in `[AGENT]` toggle, CODE requests run as
//!   agent edits through Hipparchia's own tools and end in a reviewed diff.
//!
//! Hidden and inert when the Coach is turned off or disabled via `--no-ai` / `ai=off`.

use crate::coach::{
    check_server_endpoint_access, format_coach_error, format_code_diff_summary,
    format_code_rationale_with_state, format_explain_response, format_hint_response,
    is_loopback_endpoint, remote_host_notice, CfAccessAuth, CoachHistoryTurn, CoachMode,
    CodeDiffSummary, CodeVerifyResult, DiffLineKind, EndpointAccessCheck,
    DEFAULT_COACH_CONTEXT_WINDOW, DEFAULT_COACH_ENDPOINT, DEFAULT_COACH_MODEL,
};
use crate::coach_agent::StagedEdit;
use crate::coach_catalogue::CoachRefDoc;
use crate::coach_cli::{
    cli_cloud_opt_in_notice, cli_install_hint, cli_tool_help_note, is_opencode_free_model,
    CliProbeOutcome, CliProbeState, CLI_COACH_CONTEXT_WINDOW,
};
use crate::coach_format::{parse_coach_markdown, split_thinking_output, MdBlock, MdInline};
use crate::coach_models::{
    check_disk_space_for_model, default_builtin_model, default_builtin_model_for_ram,
    default_models_dir, format_bytes_compact, is_model_downloaded, model_ram_warning,
    resolve_builtin_model, visible_builtin_models_for_gpu, CoachBuiltinModel, DiskSpaceCheck,
    COACH_BUILTIN_MODELS, RETIRED_BUILTIN_MODELS,
};
use crate::diagnostics::CompilerDiagnostic;
use crate::plugin::{
    CommandSpec, EditorPlugin, KeybindingSpec, PaneSlot, PaneSpec, PluginRegistry,
};
use crate::settings::{CliAgentTool, CoachEngine};
use crate::syntax::build_code_block_layout_job;
use crate::theme::{
    clamp_progress_fraction, mono_progress_bar, pane_toolbar, thin_hrule, MonoPalette, FONT_SIZE,
    SMALL_FONT_SIZE,
};
use eframe::egui::{
    self,
    text::{LayoutJob, TextFormat},
    FontId, Key, Margin, RichText, ScrollArea, TextEdit, Vec2,
};
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Built-in plugin entry for the local Coach panel (registered only when AI is allowed).
pub struct CoachPlugin;

impl EditorPlugin for CoachPlugin {
    fn id(&self) -> &'static str {
        "coach"
    }

    fn name(&self) -> &'static str {
        "Local AI Coach"
    }

    fn register(&self, reg: &mut PluginRegistry) {
        reg.add_pane(PaneSpec {
            id: "coach",
            title: "5: COACH",
            slot: PaneSlot::Right,
            plugin_id: self.id(),
        });
        reg.add_command(CommandSpec {
            name: "toggle-coach",
            aliases: &["ai"],
            usage: "Toggle local AI Coach",
            description: "Enable or hide the opt-in local AI Coach panel",
            plugin_id: self.id(),
        });
        reg.add_keybinding(KeybindingSpec {
            keys: "Ctrl/Cmd+K",
            context: "Global",
            description: "Toggle local AI Coach panel",
            plugin_id: self.id(),
        });
    }
}

/// Pending one-time confirmation before sending sketch code to a non-loopback host.
#[derive(Clone, PartialEq, Eq)]
pub struct PendingRemoteConfirm {
    pub host_key: String,
    pub endpoint: String,
    pub model: String,
    pub cf_client_id: String,
    pub cf_client_secret: String,
    pub from_opt_in: bool,
}

impl std::fmt::Debug for PendingRemoteConfirm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingRemoteConfirm")
            .field("host_key", &self.host_key)
            .field("endpoint", &self.endpoint)
            .field("model", &self.model)
            .field("cf_client_id", &"[REDACTED]")
            .field("cf_client_secret", &"[REDACTED]")
            .field("from_opt_in", &self.from_opt_in)
            .finish()
    }
}

/// Actions emitted by the Coach panel or opt-in dialog to [`crate::app::EditorApp`].
#[derive(Clone, PartialEq, Eq)]
pub enum CoachAction {
    ConfirmOptInBuiltIn {
        model_id: String,
    },
    ConfirmOptInExternal {
        endpoint: String,
        model: String,
        cf_client_id: String,
        cf_client_secret: String,
    },
    ConfirmOptInCli {
        tool: CliAgentTool,
        model: String,
        binary_path: Option<PathBuf>,
    },
    ConfirmCliCloudOptIn,
    RevokeCliCloudOptIn,
    SaveCliConfig {
        tool: CliAgentTool,
        model: String,
        binary_path: Option<PathBuf>,
    },
    SelectCliTool(CliAgentTool),
    SelectCliModel(String),
    BrowseCliBinary,
    ClearCliBinaryPath,
    RefreshCliProbe,
    ConfirmRemoteHost {
        host_key: String,
        endpoint: String,
        model: String,
        cf_client_id: String,
        cf_client_secret: String,
        from_opt_in: bool,
    },
    CancelRemoteHostConfirm,
    SwitchEngine(CoachEngine),
    SetExperimentalModels(bool),
    SelectBuiltinModel(String),
    DownloadBuiltinModel(String),
    CancelDownload,
    RemoveBuiltinModel(String),
    RetryBuiltInSidecar,
    SaveExternalConfig {
        endpoint: String,
        model: String,
        cf_client_id: String,
        cf_client_secret: String,
    },
    SelectExternalModel(String),
    RefreshExternalModels,
    SwitchMode(CoachMode),
    SubmitQuestion(String),
    RetryTurn(u64),
    CancelRequest,
    ClearHistory,
    ApplyVerifiedCode(String),
    /// Toggle the CLI Agent `[AGENT]` edit mode (remembered in settings).
    SetCliAgentMode(bool),
    /// Apply a staged agent edit that builds (one undo step).
    ApplyAgentEdit(u64),
    /// Discard a staged agent edit.
    RejectAgentEdit(u64),
    CloseCoach,
}

impl std::fmt::Debug for CoachAction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ConfirmOptInBuiltIn { model_id } => f
                .debug_struct("ConfirmOptInBuiltIn")
                .field("model_id", model_id)
                .finish(),
            Self::ConfirmOptInExternal {
                endpoint, model, ..
            } => f
                .debug_struct("ConfirmOptInExternal")
                .field("endpoint", endpoint)
                .field("model", model)
                .field("cf_client_id", &"[REDACTED]")
                .field("cf_client_secret", &"[REDACTED]")
                .finish(),
            Self::ConfirmOptInCli {
                tool,
                model,
                binary_path,
            } => f
                .debug_struct("ConfirmOptInCli")
                .field("tool", tool)
                .field("model", model)
                .field("binary_path", binary_path)
                .finish(),
            Self::ConfirmCliCloudOptIn => write!(f, "ConfirmCliCloudOptIn"),
            Self::RevokeCliCloudOptIn => write!(f, "RevokeCliCloudOptIn"),
            Self::SaveCliConfig {
                tool,
                model,
                binary_path,
            } => f
                .debug_struct("SaveCliConfig")
                .field("tool", tool)
                .field("model", model)
                .field("binary_path", binary_path)
                .finish(),
            Self::SelectCliTool(t) => f.debug_tuple("SelectCliTool").field(t).finish(),
            Self::SelectCliModel(m) => f.debug_tuple("SelectCliModel").field(m).finish(),
            Self::BrowseCliBinary => write!(f, "BrowseCliBinary"),
            Self::ClearCliBinaryPath => write!(f, "ClearCliBinaryPath"),
            Self::RefreshCliProbe => write!(f, "RefreshCliProbe"),
            Self::ConfirmRemoteHost {
                host_key,
                endpoint,
                model,
                from_opt_in,
                ..
            } => f
                .debug_struct("ConfirmRemoteHost")
                .field("host_key", host_key)
                .field("endpoint", endpoint)
                .field("model", model)
                .field("from_opt_in", from_opt_in)
                .finish(),
            Self::CancelRemoteHostConfirm => write!(f, "CancelRemoteHostConfirm"),
            Self::SwitchEngine(e) => f.debug_tuple("SwitchEngine").field(e).finish(),
            Self::SetExperimentalModels(b) => {
                f.debug_tuple("SetExperimentalModels").field(b).finish()
            }
            Self::SelectBuiltinModel(m) => f.debug_tuple("SelectBuiltinModel").field(m).finish(),
            Self::DownloadBuiltinModel(m) => {
                f.debug_tuple("DownloadBuiltinModel").field(m).finish()
            }
            Self::CancelDownload => write!(f, "CancelDownload"),
            Self::RemoveBuiltinModel(m) => f.debug_tuple("RemoveBuiltinModel").field(m).finish(),
            Self::RetryBuiltInSidecar => write!(f, "RetryBuiltInSidecar"),
            Self::SaveExternalConfig {
                endpoint, model, ..
            } => f
                .debug_struct("SaveExternalConfig")
                .field("endpoint", endpoint)
                .field("model", model)
                .field("cf_client_id", &"[REDACTED]")
                .field("cf_client_secret", &"[REDACTED]")
                .finish(),
            Self::SelectExternalModel(m) => f.debug_tuple("SelectExternalModel").field(m).finish(),
            Self::RefreshExternalModels => write!(f, "RefreshExternalModels"),
            Self::SwitchMode(m) => f.debug_tuple("SwitchMode").field(m).finish(),
            Self::SubmitQuestion(q) => f.debug_tuple("SubmitQuestion").field(q).finish(),
            Self::RetryTurn(id) => f.debug_tuple("RetryTurn").field(id).finish(),
            Self::CancelRequest => write!(f, "CancelRequest"),
            Self::ClearHistory => write!(f, "ClearHistory"),
            Self::ApplyVerifiedCode(c) => f.debug_tuple("ApplyVerifiedCode").field(c).finish(),
            Self::SetCliAgentMode(b) => f.debug_tuple("SetCliAgentMode").field(b).finish(),
            Self::ApplyAgentEdit(id) => f.debug_tuple("ApplyAgentEdit").field(id).finish(),
            Self::RejectAgentEdit(id) => f.debug_tuple("RejectAgentEdit").field(id).finish(),
            Self::CloseCoach => write!(f, "CloseCoach"),
        }
    }
}

/// What happened to an agent turn's staged edit after review.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentEditResolution {
    Applied,
    Rejected,
    /// `[APPLY]` was refused because the sketch changed after the agent read it.
    Stale,
}

/// Extra state for an agent edit turn (CLI Agent with `[AGENT]` on).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AgentTurnState {
    /// Live tool-activity lines (read, checked docs, compiled, proposed edit).
    pub activity: Vec<String>,
    /// `true` once the turn ended with a staged edit (built or not).
    pub proposed_edit: bool,
    /// The agent's one-line summary of its staged edit.
    pub edit_summary: String,
    /// The editor buffer the agent started from (the diff base). `[APPLY]` is refused
    /// if the buffer changed since, so an apply never overwrites newer edits.
    pub base_source: String,
    /// Set after the user clicks `[APPLY]` or `[REJECT]`.
    pub resolution: Option<AgentEditResolution>,
    /// `true` when the turn was cancelled (the staged edit, if any, was discarded).
    pub cancelled: bool,
}

/// One user/assistant exchange in the Coach conversation thread.
#[derive(Debug, Clone)]
pub struct CoachTurn {
    pub id: u64,
    pub engine: CoachEngine,
    pub mode: CoachMode,
    pub user_label: String,
    pub history_user_text: String,
    pub retry_question: String,
    pub retry_diagnostic: Option<CompilerDiagnostic>,
    pub raw_response: String,
    pub thoughts: String,
    pub answer_text: String,
    pub is_thinking: bool,
    pub streaming: bool,
    pub verifying_code: bool,
    pub retrieved_docs: Vec<&'static CoachRefDoc>,
    pub code_verify: Option<CodeVerifyResult>,
    pub code_diff: Option<CodeDiffSummary>,
    pub error: Option<String>,
    pub parsed_blocks: Vec<MdBlock>,
    /// `Some` for agent edit turns.
    pub agent: Option<AgentTurnState>,
    parsed_source_key: (usize, u64),
}

fn hash_str(s: &str) -> u64 {
    let mut h = DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

impl CoachTurn {
    pub fn new(
        id: u64,
        mode: CoachMode,
        user_label: String,
        history_user_text: String,
        retrieved_docs: Vec<&'static CoachRefDoc>,
    ) -> Self {
        Self {
            id,
            engine: CoachEngine::External,
            mode,
            user_label,
            history_user_text,
            retry_question: String::new(),
            retry_diagnostic: None,
            raw_response: String::new(),
            thoughts: String::new(),
            answer_text: String::new(),
            is_thinking: false,
            streaming: true,
            verifying_code: false,
            retrieved_docs,
            code_verify: None,
            code_diff: None,
            error: None,
            parsed_blocks: Vec::new(),
            agent: None,
            parsed_source_key: (0, 0),
        }
    }

    /// Recomputes stripped thoughts/answer text and refreshes cached Markdown blocks
    /// only when the visible answer changed.
    pub fn sync_derived(&mut self) {
        let split = split_thinking_output(&self.raw_response, self.streaming);
        self.is_thinking = split.is_thinking;
        self.thoughts = split.thoughts;

        self.answer_text = match self.mode {
            _ if self.agent.is_some() => {
                if let Some(diff) = &self.code_diff {
                    diff.prose.clone()
                } else {
                    split.answer
                }
            }
            CoachMode::Explain => format_explain_response(&self.raw_response, !self.streaming),
            CoachMode::Code => {
                if let Some(diff) = &self.code_diff {
                    diff.prose.clone()
                } else if self.streaming || self.verifying_code {
                    let rationale = format_code_rationale_with_state(&self.raw_response, false);
                    if rationale.is_empty() && !self.is_thinking {
                        "Generating minimal fix...".to_string()
                    } else {
                        rationale
                    }
                } else {
                    format_code_rationale_with_state(&self.raw_response, true)
                }
            }
            CoachMode::Hint => format_hint_response(&self.raw_response, !self.streaming),
            CoachMode::Ask => split.answer,
        };

        let key = (self.answer_text.len(), hash_str(&self.answer_text));
        if key != self.parsed_source_key {
            self.parsed_blocks = parse_coach_markdown(&self.answer_text);
            self.parsed_source_key = key;
        }
    }
}

/// UI and request state owned by the Coach panel.
pub struct CoachPaneState {
    pub opted_in: bool,
    pub open: bool,
    pub opt_in_dialog_open: bool,
    pub config_open: bool,
    pub mode: CoachMode,

    // Engine & bundled sidecar state
    pub bundled_llama_path: Option<PathBuf>,
    /// Set when the bundled `llama-server --version` startup probe fails on this host.
    pub bundled_llama_error: Option<String>,
    pub models_dir: PathBuf,
    pub engine: CoachEngine,
    pub draft_engine: CoachEngine,
    pub builtin_model_id: String,
    pub draft_builtin_model_id: String,
    pub experimental_models: bool,
    pub detected_gpu_vram_mib: Option<u64>,
    pub detected_system_ram_gb: Option<u32>,
    pub pending_download_confirm_model_id: Option<String>,
    pub downloaded_model_ids: HashSet<String>,
    pub disk_space_check: Option<DiskSpaceCheck>,

    // Active built-in model download state
    pub downloading_model_id: Option<String>,
    pub download_id: u64,
    pub download_cancel: Option<Arc<AtomicBool>>,
    pub download_bytes: u64,
    pub download_total: u64,
    pub download_error: Option<String>,

    // Active built-in sidecar state
    pub sidecar_starting: bool,
    pub sidecar_start_id: u64,
    pub sidecar_cancel: Option<Arc<AtomicBool>>,
    pub sidecar_endpoint: Option<String>,
    pub sidecar_context_size: Option<usize>,
    pub sidecar_model_id: Option<String>,
    pub sidecar_used_gpu: bool,
    pub sidecar_notice: Option<String>,
    pub sidecar_error: Option<String>,

    // External ("My own server") state
    pub endpoint: String,
    pub model: String,
    pub draft_endpoint: String,
    pub draft_model: String,
    pub trusted_remote_hosts: HashSet<String>,
    pub pending_remote_confirm: Option<PendingRemoteConfirm>,
    pub opt_in_error: Option<String>,
    pub cf_access_host: Option<String>,
    pub cf_access_client_id: String,
    pub cf_access_client_secret: String,
    pub draft_cf_access_client_id: String,
    pub draft_cf_access_client_secret: String,
    pub available_models: Vec<String>,
    pub external_model_contexts: HashMap<String, usize>,
    pub models_loading: bool,
    pub server_error: Option<String>,

    // CLI Agent ("CLI Agent") state (desktop only)
    pub cli_tool: CliAgentTool,
    pub draft_cli_tool: CliAgentTool,
    pub cli_model: String,
    pub draft_cli_model: String,
    pub cli_binary_override: Option<PathBuf>,
    pub draft_cli_binary_override: String,
    pub cli_cloud_opted_in: bool,
    /// CLI Agent `[AGENT]` toggle (off by default, remembered in settings).
    pub cli_agent_mode: bool,
    pub cli_probe_id: u64,
    pub cli_probing: bool,
    pub cli_probe: Option<CliProbeOutcome>,

    // Chat thread state (per-sketch session history)
    pub question_input: String,
    pub streaming: bool,
    pub verifying_code: bool,
    pub active_request_id: u64,
    pub cancel_flag: Option<Arc<AtomicBool>>,
    pub request_sketch_source: Option<String>,
    pub active_sketch_key: String,
    pub next_turn_id: u64,
    pub active_turn_id: Option<u64>,
    pub histories: HashMap<String, Vec<CoachTurn>>,
}

impl std::fmt::Debug for CoachPaneState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoachPaneState")
            .field("opted_in", &self.opted_in)
            .field("open", &self.open)
            .field("engine", &self.engine)
            .field("endpoint", &self.endpoint)
            .field("model", &self.model)
            .field("trusted_remote_hosts", &self.trusted_remote_hosts)
            .field("cf_access_host", &self.cf_access_host)
            .field("cf_access_client_id", &"[REDACTED]")
            .field("cf_access_client_secret", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

impl Default for CoachPaneState {
    fn default() -> Self {
        let default_builtin = default_builtin_model().id.to_string();
        Self {
            opted_in: false,
            open: false,
            opt_in_dialog_open: false,
            config_open: false,
            mode: CoachMode::Hint,
            bundled_llama_path: None,
            bundled_llama_error: None,
            models_dir: default_models_dir(),
            engine: CoachEngine::External,
            draft_engine: CoachEngine::External,
            builtin_model_id: default_builtin.clone(),
            draft_builtin_model_id: default_builtin,
            experimental_models: false,
            detected_gpu_vram_mib: None,
            detected_system_ram_gb: None,
            pending_download_confirm_model_id: None,
            downloaded_model_ids: HashSet::new(),
            disk_space_check: None,
            downloading_model_id: None,
            download_id: 0,
            download_cancel: None,
            download_bytes: 0,
            download_total: 0,
            download_error: None,
            sidecar_starting: false,
            sidecar_start_id: 0,
            sidecar_cancel: None,
            sidecar_endpoint: None,
            sidecar_context_size: None,
            sidecar_model_id: None,
            sidecar_used_gpu: false,
            sidecar_notice: None,
            sidecar_error: None,
            endpoint: DEFAULT_COACH_ENDPOINT.to_string(),
            model: DEFAULT_COACH_MODEL.to_string(),
            draft_endpoint: DEFAULT_COACH_ENDPOINT.to_string(),
            draft_model: DEFAULT_COACH_MODEL.to_string(),
            trusted_remote_hosts: HashSet::new(),
            pending_remote_confirm: None,
            opt_in_error: None,
            cf_access_host: None,
            cf_access_client_id: String::new(),
            cf_access_client_secret: String::new(),
            draft_cf_access_client_id: String::new(),
            draft_cf_access_client_secret: String::new(),
            available_models: Vec::new(),
            external_model_contexts: HashMap::new(),
            models_loading: false,
            server_error: None,
            cli_tool: CliAgentTool::default(),
            draft_cli_tool: CliAgentTool::default(),
            cli_model: String::new(),
            draft_cli_model: String::new(),
            cli_binary_override: None,
            draft_cli_binary_override: String::new(),
            cli_cloud_opted_in: false,
            cli_agent_mode: false,
            cli_probe_id: 0,
            cli_probing: false,
            cli_probe: None,
            question_input: String::new(),
            streaming: false,
            verifying_code: false,
            active_request_id: 0,
            cancel_flag: None,
            request_sketch_source: None,
            active_sketch_key: "default".to_string(),
            next_turn_id: 1,
            active_turn_id: None,
            histories: HashMap::new(),
        }
    }
}

impl CoachPaneState {
    /// Returns `true` when this build includes a runnable bundled `llama-server` binary.
    pub fn has_bundled_llama(&self) -> bool {
        self.bundled_llama_path.is_some() && self.bundled_llama_error.is_none()
    }

    /// `true` when the `[AGENT]` toggle is on and the selected CLI tool can run tool-free
    /// with only Hipparchia's MCP tools (Claude Code, OpenCode).
    pub fn agent_mode_effective(&self) -> bool {
        self.engine == CoachEngine::CliAgent
            && self.cli_agent_mode
            && self.cli_tool.supports_agent_mode()
    }

    /// Routing rule: a request becomes an agent edit only for CODE with agent mode in
    /// effect. HINT, EXPLAIN and ASK stay chat-only; with `[AGENT]` off this is always
    /// `false`, so the CLI Agent behaves exactly as the read-only phase-1 Coach.
    pub fn uses_agent_edit(&self, mode: CoachMode) -> bool {
        mode == CoachMode::Code && self.agent_mode_effective()
    }

    /// Explains why the built-in engine is unavailable (either not bundled or failed startup probe).
    pub fn bundled_llama_unavailable_reason(&self) -> String {
        if let Some(err) = &self.bundled_llama_error {
            err.clone()
        } else {
            "Note: Built-in engine is unavailable in this build (bundled llama-server not found)."
                .to_string()
        }
    }

    /// Returns the RAM-appropriate default built-in model for this machine.
    pub fn default_builtin_model(&self) -> &'static CoachBuiltinModel {
        default_builtin_model_for_ram(self.detected_system_ram_gb)
    }

    /// Re-scans `models_dir` to update which curated and retired GGUF models exist on disk.
    pub fn refresh_downloaded_models(&mut self) {
        self.downloaded_model_ids.clear();
        for model in COACH_BUILTIN_MODELS
            .iter()
            .chain(RETIRED_BUILTIN_MODELS.iter())
        {
            if is_model_downloaded(&self.models_dir, model) {
                self.downloaded_model_ids.insert(model.id.to_string());
            }
        }
    }

    /// Refreshes the free-space check for the currently highlighted built-in model.
    pub fn refresh_disk_space_check(&mut self, model_id: &str) {
        let model = resolve_builtin_model(Some(model_id));
        self.disk_space_check = Some(check_disk_space_for_model(&self.models_dir, model));
    }

    /// Returns `true` if `model_id` is present on disk in `models_dir`.
    pub fn is_builtin_downloaded(&self, model_id: &str) -> bool {
        self.downloaded_model_ids.contains(model_id)
    }

    /// Returns the curated models currently visible in the picker (hides experimental
    /// models unless `experimental_models` is enabled or already downloaded, hides
    /// GPU-VRAM-gated models unless detected GPU memory meets the threshold or already
    /// downloaded, and shows retired models only when already downloaded on disk).
    pub fn visible_models(&self) -> Vec<&'static CoachBuiltinModel> {
        let mut models =
            visible_builtin_models_for_gpu(self.experimental_models, self.detected_gpu_vram_mib);
        for m in COACH_BUILTIN_MODELS {
            if self.is_builtin_downloaded(m.id)
                && !models.iter().any(|existing| existing.id == m.id)
            {
                models.push(m);
            }
        }
        for m in RETIRED_BUILTIN_MODELS {
            if self.is_builtin_downloaded(m.id)
                && !models.iter().any(|existing| existing.id == m.id)
            {
                models.push(m);
            }
        }
        models
    }

    /// Requests a download for `model_id`: returns `Some(CoachAction::DownloadBuiltinModel)`
    /// immediately for standard models, or arms `pending_download_confirm_model_id` and
    /// returns `None` when the model requires an explicit pre-download confirmation.
    /// Retired models are never offered for download.
    pub fn request_model_download(&mut self, model_id: &str) -> Option<CoachAction> {
        let model = resolve_builtin_model(Some(model_id));
        if model.retired {
            return None;
        }
        if model.requires_download_confirm && !self.is_builtin_downloaded(model.id) {
            self.pending_download_confirm_model_id = Some(model.id.to_string());
            None
        } else {
            self.pending_download_confirm_model_id = None;
            Some(CoachAction::DownloadBuiltinModel(model.id.to_string()))
        }
    }

    /// Returns the active OpenAI-compatible base URL to send chat requests to.
    pub fn active_chat_endpoint(&self) -> Option<&str> {
        match self.engine {
            CoachEngine::BuiltIn => self.sidecar_endpoint.as_deref(),
            CoachEngine::External => Some(self.endpoint.as_str()),
            CoachEngine::CliAgent => None,
        }
    }

    /// Returns the model identifier to pass in chat requests.
    pub fn active_chat_model(&self) -> &str {
        match self.engine {
            CoachEngine::BuiltIn => &self.builtin_model_id,
            CoachEngine::External => &self.model,
            CoachEngine::CliAgent => &self.cli_model,
        }
    }

    /// Returns the host-scoped Cloudflare Access credentials for the external server, if set.
    pub fn active_cf_access_auth(&self) -> Option<CfAccessAuth> {
        if self.engine != CoachEngine::External {
            return None;
        }
        let host = self.cf_access_host.as_deref()?;
        CfAccessAuth::new(
            host,
            &self.cf_access_client_id,
            &self.cf_access_client_secret,
        )
    }

    /// Returns the active context window size in tokens for the selected engine.
    ///
    /// For external servers, uses the context window reported by `/v1/models` if available,
    /// falling back to [`DEFAULT_COACH_CONTEXT_WINDOW`].
    pub fn active_context_window(&self) -> usize {
        match self.engine {
            CoachEngine::BuiltIn => self
                .sidecar_context_size
                .unwrap_or(crate::coach_sidecar::DEFAULT_CONTEXT_SIZE as usize),
            CoachEngine::External => self
                .external_model_contexts
                .get(&self.model)
                .copied()
                .unwrap_or(DEFAULT_COACH_CONTEXT_WINDOW),
            CoachEngine::CliAgent => CLI_COACH_CONTEXT_WINDOW,
        }
    }

    /// Returns `true` when the active engine can accept chat prompts immediately.
    pub fn is_chat_ready(&self) -> bool {
        match self.engine {
            CoachEngine::BuiltIn => {
                self.sidecar_endpoint.is_some()
                    && !self.sidecar_starting
                    && self.downloading_model_id.is_none()
            }
            CoachEngine::External => {
                self.pending_remote_confirm.is_none()
                    && matches!(
                        check_server_endpoint_access(&self.endpoint, &self.trusted_remote_hosts),
                        Ok(EndpointAccessCheck::Allowed(_))
                    )
            }
            CoachEngine::CliAgent => {
                self.cli_cloud_opted_in
                    && !self.cli_probing
                    && !matches!(
                        self.cli_probe.as_ref().map(|p| &p.state),
                        Some(CliProbeState::NotInstalled | CliProbeState::NotLoggedIn { .. })
                    )
            }
        }
    }

    /// Evaluates a user-submitted external server URL + model:
    /// - Returns `Ok(Some(action))` when loopback or already trusted (ready to connect immediately).
    /// - Arms `pending_remote_confirm` and returns `Ok(None)` when a non-loopback host needs one-time confirmation.
    /// - Returns `Err(msg)` when the URL is invalid.
    pub fn request_external_connect(
        &mut self,
        raw_endpoint: &str,
        raw_model: &str,
        cf_client_id: &str,
        cf_client_secret: &str,
        from_opt_in: bool,
    ) -> Result<Option<CoachAction>, String> {
        let ep_input = if raw_endpoint.trim().is_empty() {
            DEFAULT_COACH_ENDPOINT
        } else {
            raw_endpoint.trim()
        };
        let md = if raw_model.trim().is_empty() {
            DEFAULT_COACH_MODEL.to_string()
        } else {
            raw_model.trim().to_string()
        };
        let cf_id = cf_client_id.trim().to_string();
        let cf_secret = cf_client_secret.trim().to_string();

        match check_server_endpoint_access(ep_input, &self.trusted_remote_hosts)? {
            EndpointAccessCheck::Allowed(v) => {
                self.pending_remote_confirm = None;
                self.opt_in_error = None;
                let act = if from_opt_in {
                    CoachAction::ConfirmOptInExternal {
                        endpoint: v.base_url,
                        model: md,
                        cf_client_id: cf_id,
                        cf_client_secret: cf_secret,
                    }
                } else {
                    CoachAction::SaveExternalConfig {
                        endpoint: v.base_url,
                        model: md,
                        cf_client_id: cf_id,
                        cf_client_secret: cf_secret,
                    }
                };
                Ok(Some(act))
            }
            EndpointAccessCheck::NeedsConfirmation(v) => {
                self.opt_in_error = None;
                self.pending_remote_confirm = Some(PendingRemoteConfirm {
                    host_key: v.host_key,
                    endpoint: v.base_url,
                    model: md,
                    cf_client_id: cf_id,
                    cf_client_secret: cf_secret,
                    from_opt_in,
                });
                Ok(None)
            }
        }
    }

    /// Switches the active sketch key, preserving per-sketch session history.
    pub fn set_active_sketch(&mut self, key: String) {
        if self.active_sketch_key != key {
            self.active_sketch_key = key;
            self.active_turn_id = None;
        }
    }

    /// Returns the ordered conversation turns (oldest to newest) for the active sketch.
    pub fn current_turns(&self) -> &[CoachTurn] {
        self.histories
            .get(&self.active_sketch_key)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Appends a new turn to the active sketch's session history and marks it active.
    pub fn push_turn(
        &mut self,
        mode: CoachMode,
        user_label: String,
        history_user_text: String,
        retrieved_docs: Vec<&'static CoachRefDoc>,
    ) -> u64 {
        self.push_turn_with_retry(
            mode,
            user_label,
            history_user_text,
            retrieved_docs,
            String::new(),
            None,
        )
    }

    /// Appends a new turn recording its active engine and original retry parameters.
    pub fn push_turn_with_retry(
        &mut self,
        mode: CoachMode,
        user_label: String,
        history_user_text: String,
        retrieved_docs: Vec<&'static CoachRefDoc>,
        retry_question: String,
        retry_diagnostic: Option<CompilerDiagnostic>,
    ) -> u64 {
        let id = self.next_turn_id;
        self.next_turn_id = self.next_turn_id.wrapping_add(1);
        let mut turn = CoachTurn::new(id, mode, user_label, history_user_text, retrieved_docs);
        turn.engine = self.engine;
        turn.retry_question = retry_question;
        turn.retry_diagnostic = retry_diagnostic;
        self.histories
            .entry(self.active_sketch_key.clone())
            .or_default()
            .push(turn);
        self.active_turn_id = Some(id);
        id
    }

    /// Returns a mutable handle to the currently active/streaming turn, if any.
    pub fn active_turn_mut(&mut self) -> Option<&mut CoachTurn> {
        let id = self.active_turn_id?;
        self.histories
            .get_mut(&self.active_sketch_key)?
            .iter_mut()
            .rev()
            .find(|t| t.id == id)
    }

    /// Returns the turn with `id` in the active sketch's history.
    pub fn current_turn_mut(&mut self, id: u64) -> Option<&mut CoachTurn> {
        self.histories
            .get_mut(&self.active_sketch_key)?
            .iter_mut()
            .rev()
            .find(|t| t.id == id)
    }

    /// Clears conversation history for the active sketch.
    pub fn clear_current_history(&mut self) {
        self.histories.remove(&self.active_sketch_key);
        self.active_turn_id = None;
    }

    /// Collects completed prior exchanges for the active sketch to include in follow-up prompts.
    pub fn recent_history_for_prompt(&self) -> Vec<CoachHistoryTurn> {
        self.current_turns()
            .iter()
            .filter(|t| !t.streaming && t.error.is_none())
            .filter_map(|t| {
                let cleaned = split_thinking_output(&t.raw_response, false).answer;
                let trimmed = cleaned.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(CoachHistoryTurn {
                        user: t.history_user_text.clone(),
                        assistant: trimmed.to_string(),
                    })
                }
            })
            .collect()
    }
}

const COACH_MODES_LEGEND: &str = "HINT nudges · EXPLAIN explains · CODE fixes";

/// Returns the primary action button label for the Built-in engine opt-in dialog.
pub(crate) fn builtin_opt_in_action_label(
    already_downloaded: bool,
    awaiting_confirm: bool,
) -> &'static str {
    if already_downloaded {
        "[ENABLE LOCAL COACH]"
    } else if awaiting_confirm {
        "[CONFIRM & DOWNLOAD]"
    } else {
        "[DOWNLOAD & ENABLE]"
    }
}

/// Returns the primary action button label for the External server opt-in dialog.
pub(crate) fn external_opt_in_action_label(has_pending_remote: bool) -> &'static str {
    if has_pending_remote {
        "[CONFIRM & ENABLE]"
    } else {
        "[ENABLE COACH]"
    }
}

/// Returns the status suffix appended to a built-in model entry in the model dropdown.
pub(crate) fn builtin_model_combo_suffix(
    retired: bool,
    experimental: bool,
    downloaded: bool,
) -> &'static str {
    if retired {
        " [no longer offered]"
    } else if experimental && !downloaded {
        " [experimental, download]"
    } else if experimental {
        " [experimental]"
    } else if !downloaded {
        " [download]"
    } else {
        ""
    }
}

/// Computes the clamped `[0.0, 1.0]` download progress fraction from byte counters.
pub(crate) fn download_progress_fraction(downloaded: u64, total: u64) -> f32 {
    if total == 0 {
        0.0
    } else {
        clamp_progress_fraction((downloaded as f64 / total as f64) as f32)
    }
}

fn coach_intro_copy(
    engine: CoachEngine,
    has_bundled: bool,
    endpoint: &str,
    cli_tool: CliAgentTool,
) -> String {
    if engine == CoachEngine::BuiltIn && has_bundled {
        return "Runs on this device. Your code stays here.".to_string();
    }
    if engine == CoachEngine::CliAgent {
        return match cli_tool {
            CliAgentTool::Claude => {
                "Runs your installed `claude` CLI. Your sketch is sent to Anthropic (or your configured endpoint)."
                    .to_string()
            }
            CliAgentTool::OpenCode => {
                "Runs your installed `opencode` CLI. Data destination depends on your configured OpenCode provider."
                    .to_string()
            }
            CliAgentTool::MistralVibe => {
                "Runs your installed `vibe` CLI (untested). Your sketch is sent to Mistral AI or your configured `~/.vibe` model."
                    .to_string()
            }
        };
    }
    match crate::coach::validate_server_endpoint(endpoint) {
        Ok(ep) if ep.is_loopback => "Runs on this device. Your code stays here.".to_string(),
        Ok(ep) => format!("Uses {}. Your code is sent there.", ep.host_key),
        Err(_) => "Uses your server. Your code is sent there.".to_string(),
    }
}

/// Renders the first-time opt-in confirmation modal before enabling the AI Coach.
pub fn show_coach_opt_in_dialog(
    ctx: &egui::Context,
    state: &mut CoachPaneState,
    palette: MonoPalette,
) -> Option<CoachAction> {
    if !state.opt_in_dialog_open {
        return None;
    }

    let mut action: Option<CoachAction> = None;
    let mut close_clicked = false;
    let has_bundled = state.has_bundled_llama();
    if !has_bundled && state.draft_engine == CoachEngine::BuiltIn {
        state.draft_engine = CoachEngine::External;
    }

    let frame = egui::Frame::NONE
        .fill(palette.bg)
        .stroke(palette.strong_rule())
        .inner_margin(Margin::same(8));

    egui::Window::new("COACH_OPT_IN")
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .frame(frame)
        .default_width(560.0)
        .default_pos(ctx.content_rect().center() - Vec2::new(280.0, 210.0))
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(palette.fg)
                .inner_margin(Margin::symmetric(6, 2))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("[AI COACH -- OPT-IN]").color(palette.bg),
                        );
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
            let intro_copy = coach_intro_copy(
                state.draft_engine,
                has_bundled,
                &state.draft_endpoint,
                state.draft_cli_tool,
            );
            ui.label(RichText::new(intro_copy).color(palette.fg));
            ui.add_space(4.0);
            ui.label(
                RichText::new(COACH_MODES_LEGEND)
                    .color(palette.muted)
                    .small(),
            );
            ui.add_space(6.0);
            thin_hrule(ui, palette);
            ui.add_space(6.0);

            // Engine picker (explicit data flow labels)
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Engine:").color(palette.muted).small());
                if has_bundled {
                    let builtin_active = state.draft_engine == CoachEngine::BuiltIn;
                    let builtin_lbl = if builtin_active {
                        "[Built-in local*]"
                    } else {
                        "[Built-in local]"
                    };
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(builtin_lbl)
                                    .color(if builtin_active {
                                        palette.fg
                                    } else {
                                        palette.muted
                                    })
                                    .small(),
                            )
                            .frame(false),
                        )
                        .clicked()
                    {
                        state.draft_engine = CoachEngine::BuiltIn;
                        state.refresh_disk_space_check(&state.draft_builtin_model_id.clone());
                    }
                }
                let server_active = state.draft_engine == CoachEngine::External;
                let server_lbl = if server_active {
                    "[My Server*]"
                } else {
                    "[My Server]"
                };
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(server_lbl)
                                .color(if server_active {
                                    palette.fg
                                } else {
                                    palette.muted
                                })
                                .small(),
                        )
                        .frame(false),
                    )
                    .clicked()
                {
                    state.draft_engine = CoachEngine::External;
                }
                let cli_active = state.draft_engine == CoachEngine::CliAgent;
                let cli_lbl = if cli_active {
                    "[CLI Agent*]"
                } else {
                    "[CLI Agent]"
                };
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(cli_lbl)
                                .color(if cli_active {
                                    palette.fg
                                } else {
                                    palette.muted
                                })
                                .small(),
                        )
                        .frame(false),
                    )
                    .on_hover_text("Use an installed CLI agent (Claude Code, OpenCode, Mistral Vibe)")
                    .clicked()
                {
                    state.draft_engine = CoachEngine::CliAgent;
                }
            });

            if !has_bundled {
                ui.add_space(2.0);
                ui.label(
                    RichText::new(state.bundled_llama_unavailable_reason())
                        .color(palette.muted)
                        .small(),
                );
            }

            ui.add_space(6.0);

            if state.draft_engine == CoachEngine::BuiltIn && has_bundled {
                ui.add(
                    egui::Label::new(
                        RichText::new(
                            "Pick a local model to download (Q4_K_M GGUF, SHA-256 verified):",
                        )
                        .color(palette.muted)
                        .small(),
                    )
                    .wrap(),
                );
                ui.add_space(2.0);
                {
                    let mut exp = state.experimental_models;
                    if ui
                        .checkbox(
                            &mut exp,
                            RichText::new("Experimental models")
                                .color(palette.muted)
                                .small(),
                        )
                        .changed()
                    {
                        state.experimental_models = exp;
                        state.pending_download_confirm_model_id = None;
                        if !exp
                            && resolve_builtin_model(Some(&state.draft_builtin_model_id))
                                .experimental
                            && !state.is_builtin_downloaded(&state.draft_builtin_model_id)
                        {
                            state.draft_builtin_model_id =
                                state.default_builtin_model().id.to_string();
                            state.refresh_disk_space_check(
                                &state.draft_builtin_model_id.clone(),
                            );
                        }
                    }
                }
                ui.add_space(4.0);

                let recommended_default_id = state.default_builtin_model().id;
                for model in state.visible_models() {
                    let selected = state.draft_builtin_model_id == model.id;
                    let installed = state.is_builtin_downloaded(model.id);
                    let marker = if selected { "(*)" } else { "( )" };
                    let mut desc = format!(
                        "{marker} {}  ({}, {}, >={} GB RAM)",
                        model.label,
                        format_bytes_compact(model.size_bytes),
                        model.license,
                        model.recommended_ram_gb,
                    );
                    if model.id == recommended_default_id {
                        desc.push_str(" [default]");
                    } else if let Some(note) = model.note.filter(|n| *n != "default") {
                        desc.push_str(&format!(" [{note}]"));
                    }
                    if installed {
                        desc.push_str(" [INSTALLED]");
                    }
                    let text_color = if selected { palette.fg } else { palette.muted };
                    if model.retired && installed {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("[REMOVE]").clicked() {
                                action = Some(CoachAction::RemoveBuiltinModel(
                                    model.id.to_string(),
                                ));
                            }
                            ui.with_layout(
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(desc).color(text_color).small(),
                                            )
                                            .frame(false)
                                            .wrap(),
                                        )
                                        .clicked()
                                    {
                                        state.draft_builtin_model_id = model.id.to_string();
                                        state.pending_download_confirm_model_id = None;
                                        state.refresh_disk_space_check(model.id);
                                    }
                                },
                            );
                        });
                    } else if ui
                        .add(
                            egui::Button::new(RichText::new(desc).color(text_color).small())
                                .frame(false)
                                .wrap(),
                        )
                        .clicked()
                    {
                        state.draft_builtin_model_id = model.id.to_string();
                        state.pending_download_confirm_model_id = None;
                        state.refresh_disk_space_check(model.id);
                    }
                }

                ui.add_space(6.0);
                let selected_model = resolve_builtin_model(Some(&state.draft_builtin_model_id));
                let already_downloaded = state.is_builtin_downloaded(selected_model.id);
                if let Some(space) = &state.disk_space_check {
                    let space_color = if space.sufficient || already_downloaded {
                        palette.muted
                    } else {
                        palette.fg
                    };
                    ui.add(
                        egui::Label::new(
                            RichText::new(&space.summary_text).color(space_color).small(),
                        )
                        .wrap(),
                    );
                }
                if let Some(ram_warn) =
                    model_ram_warning(selected_model, state.detected_system_ram_gb)
                {
                    ui.add(
                        egui::Label::new(RichText::new(ram_warn).color(palette.fg).small()).wrap(),
                    );
                }
                ui.add(
                    egui::Label::new(
                        RichText::new(format!(
                            "Stored in {} -- delete anytime with [REMOVE].",
                            state.models_dir.display()
                        ))
                        .color(palette.muted)
                        .small(),
                    )
                    .wrap(),
                );

                // Explicit confirmation box for experimental / non-production models before download
                let awaiting_confirm = !already_downloaded
                    && selected_model.requires_download_confirm
                    && state.pending_download_confirm_model_id.as_deref()
                        == Some(selected_model.id);
                if awaiting_confirm {
                    ui.add_space(6.0);
                    egui::Frame::NONE
                        .fill(palette.surface)
                        .stroke(palette.strong_rule())
                        .inner_margin(Margin::same(6))
                        .show(ui, |ui| {
                            let kind = if selected_model.experimental {
                                "experimental"
                            } else {
                                "large"
                            };
                            ui.label(
                                RichText::new(format!(
                                    "Confirm {kind} download: {} ({})",
                                    selected_model.label,
                                    format_bytes_compact(selected_model.size_bytes),
                                ))
                                .color(palette.fg)
                                .strong()
                                .small(),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "Licence: {}. {}.",
                                    selected_model.license,
                                    selected_model.note.unwrap_or("Large model download")
                                ))
                                .color(palette.muted)
                                .small(),
                            );
                        });
                }

                ui.add_space(8.0);
                thin_hrule(ui, palette);
                ui.add_space(6.0);

                let insufficient_space = !already_downloaded
                    && state
                        .disk_space_check
                        .as_ref()
                        .is_some_and(|s| !s.sufficient);
                let confirm_label =
                    builtin_opt_in_action_label(already_downloaded, awaiting_confirm);

                ui.horizontal(|ui| {
                    if ui.button("[CANCEL]").clicked() {
                        state.pending_download_confirm_model_id = None;
                        close_clicked = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let btn = ui.add_enabled(
                            !insufficient_space,
                            egui::Button::new(RichText::new(confirm_label).strong())
                                .stroke(palette.strong_rule()),
                        );
                        if btn.clicked() {
                            if !already_downloaded
                                && selected_model.requires_download_confirm
                                && !awaiting_confirm
                            {
                                state.pending_download_confirm_model_id =
                                    Some(selected_model.id.to_string());
                            } else {
                                state.pending_download_confirm_model_id = None;
                                action = Some(CoachAction::ConfirmOptInBuiltIn {
                                    model_id: selected_model.id.to_string(),
                                });
                            }
                        }
                    });
                });
            } else if state.draft_engine == CoachEngine::CliAgent {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Tool:").color(palette.muted).small());
                    for tool in CliAgentTool::ALL {
                        let selected = state.draft_cli_tool == *tool;
                        let lbl = if selected {
                            format!("[{}*]", tool.display_name())
                        } else {
                            format!("[{}]", tool.display_name())
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(lbl)
                                        .color(if selected {
                                            palette.fg
                                        } else {
                                            palette.muted
                                        })
                                        .small(),
                                )
                                .frame(false),
                            )
                            .clicked()
                        {
                            state.draft_cli_tool = *tool;
                        }
                    }
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Model:   ").color(palette.muted).small());
                    ui.add(
                        TextEdit::singleline(&mut state.draft_cli_model)
                            .hint_text("optional (leave blank for tool default)")
                            .desired_width(f32::INFINITY),
                    );
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Binary:  ").color(palette.muted).small());
                    if ui.small_button("[BROWSE]").clicked() {
                        action = Some(CoachAction::BrowseCliBinary);
                    }
                    ui.add(
                        TextEdit::singleline(&mut state.draft_cli_binary_override)
                            .hint_text("auto-discover")
                            .desired_width(f32::INFINITY),
                    );
                });
                ui.add_space(6.0);

                let notice = cli_cloud_opt_in_notice(
                    state.draft_cli_tool,
                    (!state.draft_cli_model.trim().is_empty())
                        .then_some(state.draft_cli_model.as_str()),
                );
                egui::Frame::NONE
                    .fill(palette.surface)
                    .stroke(palette.strong_rule())
                    .inner_margin(Margin::same(6))
                    .show(ui, |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(&notice.title)
                                    .color(palette.fg)
                                    .strong()
                                    .small(),
                            )
                            .wrap(),
                        );
                        ui.add_space(2.0);
                        ui.add(
                            egui::Label::new(
                                RichText::new(&notice.intro).color(palette.muted).small(),
                            )
                            .wrap(),
                        );
                        for bullet in &notice.bullets {
                            ui.add_space(2.0);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(format!("- {bullet}"))
                                        .color(palette.muted)
                                        .small(),
                                )
                                .wrap(),
                            );
                        }
                        if let Some(untested) = notice.untested_note {
                            ui.add_space(3.0);
                            ui.add(
                                egui::Label::new(
                                    RichText::new(untested).color(palette.fg).small(),
                                )
                                .wrap(),
                            );
                        }
                    });

                ui.add_space(8.0);
                thin_hrule(ui, palette);
                ui.add_space(6.0);

                ui.horizontal(|ui| {
                    if ui.button("[CANCEL]").clicked() {
                        close_clicked = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("[I UNDERSTAND -- ENABLE CLI AGENT]").strong(),
                                )
                                .stroke(palette.strong_rule()),
                            )
                            .clicked()
                        {
                            let override_path = {
                                let t = state.draft_cli_binary_override.trim();
                                (!t.is_empty()).then(|| PathBuf::from(t))
                            };
                            action = Some(CoachAction::ConfirmOptInCli {
                                tool: state.draft_cli_tool,
                                model: state.draft_cli_model.trim().to_string(),
                                binary_path: override_path,
                            });
                        }
                    });
                });
            } else {
                let ep_changed = ui
                    .horizontal(|ui| {
                        ui.label(RichText::new("Endpoint:").color(palette.muted).small());
                        ui.add(
                            TextEdit::singleline(&mut state.draft_endpoint)
                                .desired_width(f32::INFINITY),
                        )
                        .changed()
                    })
                    .inner;
                if ep_changed {
                    state.pending_remote_confirm = None;
                    state.opt_in_error = None;
                }
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Model:   ").color(palette.muted).small());
                    ui.add(
                        TextEdit::singleline(&mut state.draft_model)
                            .desired_width(f32::INFINITY),
                    );
                });
                ui.add_space(4.0);
                egui::CollapsingHeader::new(
                    RichText::new("Cloudflare Access service token (optional)")
                        .color(palette.muted)
                        .small(),
                )
                .id_salt("coach_optin_cf_access")
                .default_open(
                    !state.draft_cf_access_client_id.is_empty()
                        || !state.draft_cf_access_client_secret.is_empty(),
                )
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Client ID:    ").color(palette.muted).small());
                        ui.add(
                            TextEdit::singleline(&mut state.draft_cf_access_client_id)
                                .desired_width(f32::INFINITY),
                        );
                    });
                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Client Secret:").color(palette.muted).small());
                        ui.add(
                            TextEdit::singleline(&mut state.draft_cf_access_client_secret)
                                .password(true)
                                .desired_width(f32::INFINITY),
                        );
                    });
                    ui.label(
                        RichText::new(
                            "Sent only to this server host as CF-Access-Client-Id / CF-Access-Client-Secret (stored locally in settings.txt).",
                        )
                        .color(palette.muted)
                        .small(),
                    );
                });
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "Any http:// or https:// OpenAI-compatible server (listed via GET /v1/models). Local Ollama: {DEFAULT_COACH_ENDPOINT}"
                    ))
                    .color(palette.muted)
                    .small(),
                );

                if let Some(err) = &state.opt_in_error {
                    ui.add_space(6.0);
                    egui::Frame::NONE
                        .fill(palette.surface)
                        .stroke(palette.strong_rule())
                        .inner_margin(Margin::same(6))
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(RichText::new(err).color(palette.fg).small())
                                    .wrap(),
                            );
                        });
                }

                let pending_optin = state
                    .pending_remote_confirm
                    .as_ref()
                    .filter(|p| p.from_opt_in)
                    .cloned();
                if let Some(pending) = &pending_optin {
                    ui.add_space(6.0);
                    egui::Frame::NONE
                        .fill(palette.surface)
                        .stroke(palette.strong_rule())
                        .inner_margin(Margin::same(6))
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(remote_host_notice(&pending.host_key))
                                        .color(palette.fg)
                                        .strong()
                                        .small(),
                                )
                                .wrap(),
                            );
                        });
                }

                ui.add_space(8.0);
                thin_hrule(ui, palette);
                ui.add_space(6.0);

                let primary_lbl = external_opt_in_action_label(pending_optin.is_some());

                ui.horizontal(|ui| {
                    if ui.button("[CANCEL]").clicked() {
                        state.pending_remote_confirm = None;
                        state.opt_in_error = None;
                        close_clicked = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(RichText::new(primary_lbl).strong())
                                    .stroke(palette.strong_rule()),
                            )
                            .clicked()
                        {
                            if let Some(pending) = pending_optin {
                                state.pending_remote_confirm = None;
                                action = Some(CoachAction::ConfirmRemoteHost {
                                    host_key: pending.host_key,
                                    endpoint: pending.endpoint,
                                    model: pending.model,
                                    cf_client_id: state.draft_cf_access_client_id.trim().to_string(),
                                    cf_client_secret: state
                                        .draft_cf_access_client_secret
                                        .trim()
                                        .to_string(),
                                    from_opt_in: true,
                                });
                            } else {
                                let ep = state.draft_endpoint.clone();
                                let md = state.draft_model.clone();
                                let cf_id = state.draft_cf_access_client_id.clone();
                                let cf_sec = state.draft_cf_access_client_secret.clone();
                                match state.request_external_connect(
                                    &ep, &md, &cf_id, &cf_sec, true,
                                ) {
                                    Ok(Some(act)) => action = Some(act),
                                    Ok(None) => {}
                                    Err(msg) => state.opt_in_error = Some(msg),
                                }
                            }
                        }
                    });
                });
            }
        });

    if close_clicked {
        state.opt_in_dialog_open = false;
    }

    action
}

/// Renders the right-hand monochrome Coach panel when enabled and open.
pub fn show_coach_panel(
    ui: &mut egui::Ui,
    state: &mut CoachPaneState,
    read_only_doc: bool,
    syntax_enabled: bool,
    palette: MonoPalette,
) -> Option<CoachAction> {
    if !state.open {
        return None;
    }

    let mut action: Option<CoachAction> = None;
    let has_bundled = state.has_bundled_llama();

    let panel_frame = egui::Frame::NONE
        .fill(palette.bg)
        .inner_margin(Margin::ZERO);

    egui::Panel::right("coach_panel")
        .resizable(true)
        .default_size(350.0)
        .min_size(260.0)
        .max_size(560.0)
        .frame(panel_frame)
        .show(ui, |ui| {
            // Crisp 1px left vertical border separating Render from Coach.
            let rect = ui.max_rect();
            ui.painter().line_segment(
                [
                    egui::pos2(rect.left() + 0.5, rect.top()),
                    egui::pos2(rect.left() + 0.5, rect.bottom()),
                ],
                palette.rule(),
            );

            // Toolbar: [COACH] + mode tabs + clear + config + close
            let has_history = !state.current_turns().is_empty();
            pane_toolbar(ui, palette, "[COACH]", true, |ui, fg| {
                ui.spacing_mut().item_spacing.x = 3.0;
                if ui
                    .add(egui::Button::new(RichText::new("[X]").color(fg).small()).frame(false))
                    .on_hover_text("Turn off Coach panel (stops built-in engine)")
                    .clicked()
                {
                    action = Some(CoachAction::CloseCoach);
                }
                let cfg_lbl = if state.config_open { "[CFG*]" } else { "[CFG]" };
                if ui
                    .add(egui::Button::new(RichText::new(cfg_lbl).color(fg).small()).frame(false))
                    .on_hover_text("Configure engine, models, and local/remote server")
                    .clicked()
                {
                    state.config_open = !state.config_open;
                    if state.config_open {
                        state.draft_engine = state.engine;
                        state.draft_endpoint = state.endpoint.clone();
                        state.draft_model = state.model.clone();
                        state.draft_cf_access_client_id = state.cf_access_client_id.clone();
                        state.draft_cf_access_client_secret = state.cf_access_client_secret.clone();
                        state.draft_builtin_model_id = state.builtin_model_id.clone();
                        state.draft_cli_tool = state.cli_tool;
                        state.draft_cli_model = state.cli_model.clone();
                        state.draft_cli_binary_override = state
                            .cli_binary_override
                            .as_ref()
                            .map(|p| p.display().to_string())
                            .unwrap_or_default();
                        state.refresh_downloaded_models();
                        state.refresh_disk_space_check(&state.builtin_model_id.clone());
                    }
                }
                if has_history
                    && ui
                        .add(
                            egui::Button::new(RichText::new("[CLEAR]").color(palette.muted).small())
                                .frame(false),
                        )
                        .on_hover_text("Clear conversation history for this sketch")
                        .clicked()
                {
                    action = Some(CoachAction::ClearHistory);
                }
                ui.label(RichText::new("|").color(palette.muted).small());

                // Right-to-left order: CODE, EXPLAIN, HINT -> displays HINT EXPLAIN CODE
                for mode in [CoachMode::Code, CoachMode::Explain, CoachMode::Hint] {
                    let active = state.mode == mode;
                    let lbl = if active {
                        format!("[{}*]", mode.label())
                    } else {
                        format!("[{}]", mode.label())
                    };
                    let color = if active { palette.fg } else { palette.muted };
                    if ui
                        .add(
                            egui::Button::new(RichText::new(lbl).color(color).small()).frame(false),
                        )
                        .clicked()
                    {
                        action = Some(CoachAction::SwitchMode(mode));
                    }
                }
            });

            // Model picker & status bar
            egui::Frame::NONE
                .fill(palette.surface)
                .inner_margin(Margin::symmetric(6, 3))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if state.engine == CoachEngine::CliAgent {
                            ui.label(
                                RichText::new(format!("[CLI: {}]", state.cli_tool.badge_label()))
                                    .color(palette.fg)
                                    .strong()
                                    .small(),
                            );
                        } else {
                            ui.label(RichText::new("model:").color(palette.muted).small());
                        }
                        match state.engine {
                            CoachEngine::BuiltIn => {
                                let current = resolve_builtin_model(Some(&state.builtin_model_id));
                                let mut selected = current.id.to_string();
                                let selected_label = if current.retired {
                                    format!("{} [no longer offered]", current.label)
                                } else {
                                    current.label.to_string()
                                };
                                let combo_w = (ui.available_width() - 105.0).clamp(90.0, 155.0);
                                egui::ComboBox::from_id_salt("coach_builtin_model_combo")
                                    .selected_text(RichText::new(selected_label).small())
                                    .width(combo_w)
                                    .show_ui(ui, |ui| {
                                        for m in state.visible_models() {
                                            let suffix = builtin_model_combo_suffix(
                                                m.retired,
                                                m.experimental,
                                                state.is_builtin_downloaded(m.id),
                                            );
                                            let lbl = format!("{}{}", m.label, suffix);
                                            if ui
                                                .selectable_value(
                                                    &mut selected,
                                                    m.id.to_string(),
                                                    RichText::new(lbl).small(),
                                                )
                                                .changed()
                                            {
                                                action = Some(CoachAction::SelectBuiltinModel(
                                                    m.id.to_string(),
                                                ));
                                            }
                                        }
                                    });

                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let status = if state.streaming {
                                            "STREAMING...".to_string()
                                        } else if state.verifying_code {
                                            "VERIFYING...".to_string()
                                        } else if state.downloading_model_id.is_some() {
                                            let pct = if state.download_total > 0 {
                                                ((state.download_bytes as f64
                                                    / state.download_total as f64)
                                                    * 100.0)
                                                    .clamp(0.0, 100.0)
                                                    .round()
                                                    as u32
                                            } else {
                                                0
                                            };
                                            format!("DL {pct}%")
                                        } else if state.sidecar_starting {
                                            "STARTING...".to_string()
                                        } else if state.sidecar_error.is_some()
                                            || state.download_error.is_some()
                                            || (state.server_error.is_some()
                                                && state.sidecar_endpoint.is_none())
                                        {
                                            "ERROR".to_string()
                                        } else if state.sidecar_endpoint.is_some() {
                                            if state.sidecar_used_gpu {
                                                "BUILT-IN".to_string()
                                            } else {
                                                "BUILT-IN (CPU)".to_string()
                                            }
                                        } else {
                                            "NOT READY".to_string()
                                        };
                                        ui.label(RichText::new(status).color(palette.muted).small());
                                    },
                                );
                            }
                            CoachEngine::External => {
                                if !state.available_models.is_empty() {
                                    let mut selected = state.model.clone();
                                    let combo_w =
                                        (ui.available_width() - 125.0).clamp(80.0, 145.0);
                                    egui::ComboBox::from_id_salt("coach_model_combo")
                                        .selected_text(RichText::new(&selected).small())
                                        .width(combo_w)
                                        .show_ui(ui, |ui| {
                                            for m in &state.available_models {
                                                if ui
                                                    .selectable_value(
                                                        &mut selected,
                                                        m.clone(),
                                                        RichText::new(m).small(),
                                                    )
                                                    .changed()
                                                {
                                                    action = Some(
                                                        CoachAction::SelectExternalModel(m.clone()),
                                                    );
                                                }
                                            }
                                        });
                                } else {
                                    ui.label(
                                        RichText::new(&state.model).color(palette.fg).small(),
                                    );
                                }

                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new("[REFRESH]")
                                                        .color(palette.muted)
                                                        .small(),
                                                )
                                                .frame(false),
                                            )
                                            .on_hover_text("Reload models from GET /v1/models")
                                            .clicked()
                                        {
                                            action = Some(CoachAction::RefreshExternalModels);
                                        }

                                        let status = if state.streaming {
                                            "STREAMING..."
                                        } else if state.verifying_code {
                                            "VERIFYING..."
                                        } else if state.models_loading {
                                            "CONNECTING..."
                                        } else if state.pending_remote_confirm.is_some()
                                            || !state.is_chat_ready()
                                        {
                                            "CONFIRM"
                                        } else if state.server_error.is_some() {
                                            "OFFLINE"
                                        } else if is_loopback_endpoint(&state.endpoint) {
                                            "LOCAL"
                                        } else {
                                            "REMOTE"
                                        };
                                        ui.label(
                                            RichText::new(status).color(palette.muted).small(),
                                        );
                                    },
                                );
                            }
                            CoachEngine::CliAgent => {
                                let probed_models = state
                                    .cli_probe
                                    .as_ref()
                                    .filter(|p| p.tool == state.cli_tool)
                                    .map(|p| p.available_models.as_slice())
                                    .unwrap_or(&[]);
                                if !probed_models.is_empty() {
                                    let mut selected = if state.cli_model.trim().is_empty() {
                                        "default".to_string()
                                    } else {
                                        state.cli_model.clone()
                                    };
                                    let combo_w =
                                        (ui.available_width() - 175.0).clamp(72.0, 135.0);
                                    egui::ComboBox::from_id_salt("coach_cli_model_combo")
                                        .selected_text(RichText::new(&selected).small())
                                        .width(combo_w)
                                        .show_ui(ui, |ui| {
                                            for m in probed_models {
                                                if ui
                                                    .selectable_value(
                                                        &mut selected,
                                                        m.clone(),
                                                        RichText::new(m).small(),
                                                    )
                                                    .changed()
                                                {
                                                    let stored = if m == "default" {
                                                        String::new()
                                                    } else {
                                                        m.clone()
                                                    };
                                                    action = Some(CoachAction::SelectCliModel(stored));
                                                }
                                            }
                                        });
                                } else {
                                    let model_lbl = if state.cli_model.trim().is_empty() {
                                        "default"
                                    } else {
                                        state.cli_model.as_str()
                                    };
                                    ui.label(RichText::new(model_lbl).color(palette.muted).small());
                                }

                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new("[REFRESH]")
                                                        .color(palette.muted)
                                                        .small(),
                                                )
                                                .frame(false),
                                            )
                                            .on_hover_text("Re-check CLI binary, version, and login status")
                                            .clicked()
                                        {
                                            action = Some(CoachAction::RefreshCliProbe);
                                        }

                                        agent_mode_toggle(ui, state, palette, &mut action);

                                        let status = if state.streaming {
                                            "STREAMING..."
                                        } else if state.verifying_code {
                                            "VERIFYING..."
                                        } else if !state.cli_cloud_opted_in {
                                            "OPT-IN"
                                        } else if state.cli_probing {
                                            "PROBING..."
                                        } else {
                                            match state.cli_probe.as_ref().map(|p| &p.state) {
                                                Some(CliProbeState::Ready) => "READY",
                                                Some(CliProbeState::NotInstalled) => "NOT FOUND",
                                                Some(CliProbeState::NotLoggedIn { .. }) => "SIGN IN",
                                                Some(CliProbeState::Failed { .. }) => "ERROR",
                                                None => "READY",
                                            }
                                        };
                                        ui.label(
                                            RichText::new(status).color(palette.muted).small(),
                                        );
                                    },
                                );
                            }
                        }
                    });
                });
            thin_hrule(ui, palette);

            // Collapsible [CFG] drawer
            if state.config_open {
                egui::Frame::NONE
                    .fill(palette.bg)
                    .inner_margin(Margin::symmetric(6, 5))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("engine:").color(palette.muted).small());
                            if has_bundled {
                                let is_builtin = state.engine == CoachEngine::BuiltIn;
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(if is_builtin {
                                                "[Built-in local*]"
                                            } else {
                                                "[Built-in local]"
                                            })
                                            .color(if is_builtin {
                                                palette.fg
                                            } else {
                                                palette.muted
                                            })
                                            .small(),
                                        )
                                        .frame(false),
                                    )
                                    .clicked()
                                    && !is_builtin
                                {
                                    action = Some(CoachAction::SwitchEngine(CoachEngine::BuiltIn));
                                }
                            }
                            let is_external = state.engine == CoachEngine::External;
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(if is_external {
                                            "[My Server*]"
                                        } else {
                                            "[My Server]"
                                        })
                                        .color(if is_external {
                                            palette.fg
                                        } else {
                                            palette.muted
                                        })
                                        .small(),
                                    )
                                    .frame(false),
                                )
                                .clicked()
                                && !is_external
                            {
                                action = Some(CoachAction::SwitchEngine(CoachEngine::External));
                            }
                            let is_cli = state.engine == CoachEngine::CliAgent;
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(if is_cli {
                                            "[CLI Agent*]"
                                        } else {
                                            "[CLI Agent]"
                                        })
                                        .color(if is_cli {
                                            palette.fg
                                        } else {
                                            palette.muted
                                        })
                                        .small(),
                                    )
                                    .frame(false),
                                )
                                .clicked()
                                && !is_cli
                            {
                                action = Some(CoachAction::SwitchEngine(CoachEngine::CliAgent));
                            }
                        });

                        if !has_bundled {
                            ui.label(
                                RichText::new(state.bundled_llama_unavailable_reason())
                                    .color(palette.muted)
                                    .small(),
                            );
                        }

                        ui.add_space(4.0);

                        match state.engine {
                            CoachEngine::BuiltIn => {
                                let downloading_id = state.downloading_model_id.clone();
                                let visible = state.visible_models();
                                for model in visible {
                                    let is_selected = state.builtin_model_id == model.id;
                                    let is_downloaded = state.is_builtin_downloaded(model.id);
                                    let is_downloading =
                                        downloading_id.as_deref() == Some(model.id);
                                    let name_color =
                                        if is_selected { palette.fg } else { palette.muted };
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if is_downloading {
                                                if ui.small_button("[CANCEL]").clicked() {
                                                    action = Some(CoachAction::CancelDownload);
                                                }
                                            } else if is_downloaded {
                                                if ui.small_button("[REMOVE]").clicked() {
                                                    action = Some(CoachAction::RemoveBuiltinModel(
                                                        model.id.to_string(),
                                                    ));
                                                }
                                                if !is_selected && ui.small_button("[USE]").clicked()
                                                {
                                                    action = Some(CoachAction::SelectBuiltinModel(
                                                        model.id.to_string(),
                                                    ));
                                                }
                                            } else if !model.retired
                                                && downloading_id.is_none()
                                                && ui.small_button("[DOWNLOAD]").clicked()
                                            {
                                                if let Some(dl_act) =
                                                    state.request_model_download(model.id)
                                                {
                                                    action = Some(dl_act);
                                                }
                                            }
                                            ui.with_layout(
                                                egui::Layout::left_to_right(egui::Align::Center),
                                                |ui| {
                                                    ui.add(
                                                        egui::Label::new(
                                                            RichText::new(model.label)
                                                                .color(name_color)
                                                                .small(),
                                                        )
                                                        .truncate(),
                                                    );
                                                },
                                            );
                                        },
                                    );
                                    let mut meta = format!(
                                        "  {}, {}",
                                        format_bytes_compact(model.size_bytes),
                                        model.license
                                    );
                                    if model.retired {
                                        meta.push_str(" [no longer offered]");
                                    }
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(meta).color(palette.muted).small(),
                                        )
                                        .wrap(),
                                    );
                                    if (model.experimental || model.requires_download_confirm)
                                        && !model.retired
                                    {
                                        if let Some(note) = model.note {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!("  {note}"))
                                                        .color(palette.muted)
                                                        .small(),
                                                )
                                                .wrap(),
                                            );
                                        }
                                    }
                                    if !is_downloaded
                                        && model.requires_download_confirm
                                        && state.pending_download_confirm_model_id.as_deref()
                                            == Some(model.id)
                                    {
                                        ui.horizontal_wrapped(|ui| {
                                            ui.label(
                                                RichText::new(format!(
                                                    "  Confirm {} download?",
                                                    format_bytes_compact(model.size_bytes)
                                                ))
                                                .color(palette.fg)
                                                .small(),
                                            );
                                            if ui.small_button("[CONFIRM & DOWNLOAD]").clicked() {
                                                state.pending_download_confirm_model_id = None;
                                                action = Some(CoachAction::DownloadBuiltinModel(
                                                    model.id.to_string(),
                                                ));
                                            }
                                            if ui.small_button("[CANCEL]").clicked() {
                                                state.pending_download_confirm_model_id = None;
                                            }
                                        });
                                    }
                                }
                                ui.add_space(2.0);
                                let mut exp = state.experimental_models;
                                if ui
                                    .checkbox(
                                        &mut exp,
                                        RichText::new("Experimental models")
                                            .color(palette.muted)
                                            .small(),
                                    )
                                    .changed()
                                {
                                    action = Some(CoachAction::SetExperimentalModels(exp));
                                }
                                if let Some(space) = &state.disk_space_check {
                                    ui.add_space(2.0);
                                    ui.label(
                                        RichText::new(&space.summary_text)
                                            .color(palette.muted)
                                            .small(),
                                    );
                                }
                                let active_builtin =
                                    resolve_builtin_model(Some(&state.builtin_model_id));
                                if let Some(ram_warn) =
                                    model_ram_warning(active_builtin, state.detected_system_ram_gb)
                                {
                                    ui.add_space(2.0);
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(ram_warn).color(palette.fg).small(),
                                        )
                                        .wrap(),
                                    );
                                }
                            }
                            CoachEngine::External => {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("url:  ").color(palette.muted).small());
                                    ui.add(
                                        TextEdit::singleline(&mut state.draft_endpoint)
                                            .desired_width(f32::INFINITY),
                                    );
                                });
                                ui.add_space(2.0);
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("model:").color(palette.muted).small());
                                    ui.add(
                                        TextEdit::singleline(&mut state.draft_model)
                                            .desired_width(f32::INFINITY),
                                    );
                                });
                                ui.add_space(3.0);
                                egui::CollapsingHeader::new(
                                    RichText::new("Cloudflare Access token (optional)")
                                        .color(palette.muted)
                                        .small(),
                                )
                                .id_salt("coach_cfg_cf_access")
                                .default_open(
                                    !state.draft_cf_access_client_id.is_empty()
                                        || !state.draft_cf_access_client_secret.is_empty(),
                                )
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new("id:   ").color(palette.muted).small(),
                                        );
                                        ui.add(
                                            TextEdit::singleline(
                                                &mut state.draft_cf_access_client_id,
                                            )
                                            .desired_width(f32::INFINITY),
                                        );
                                    });
                                    ui.add_space(2.0);
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new("sec:  ").color(palette.muted).small(),
                                        );
                                        ui.add(
                                            TextEdit::singleline(
                                                &mut state.draft_cf_access_client_secret,
                                            )
                                            .password(true)
                                            .desired_width(f32::INFINITY),
                                        );
                                    });
                                    ui.label(
                                        RichText::new(
                                            "Sent only to this server host (stored in settings.txt).",
                                        )
                                        .color(palette.muted)
                                        .small(),
                                    );
                                });
                                ui.add_space(3.0);
                                ui.horizontal_wrapped(|ui| {
                                    if ui.small_button("[SAVE & CONNECT]").clicked() {
                                        let ep = state.draft_endpoint.clone();
                                        let md = state.draft_model.clone();
                                        let cf_id = state.draft_cf_access_client_id.clone();
                                        let cf_sec = state.draft_cf_access_client_secret.clone();
                                        match state.request_external_connect(
                                            &ep, &md, &cf_id, &cf_sec, false,
                                        ) {
                                            Ok(Some(act)) => {
                                                state.server_error = None;
                                                state.config_open = false;
                                                action = Some(act);
                                            }
                                            Ok(None) => {
                                                state.server_error = None;
                                            }
                                            Err(msg) => {
                                                state.server_error = Some(msg);
                                            }
                                        }
                                    }
                                    ui.label(
                                        RichText::new("http(s):// OpenAI-compatible")
                                            .color(palette.muted)
                                            .small(),
                                    );
                                });
                            }
                            CoachEngine::CliAgent => {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(RichText::new("tool: ").color(palette.muted).small());
                                    for tool in CliAgentTool::ALL {
                                        let active = state.cli_tool == *tool;
                                        let lbl = if active {
                                            format!("[{}*]", tool.display_name())
                                        } else {
                                            format!("[{}]", tool.display_name())
                                        };
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(lbl)
                                                        .color(if active {
                                                            palette.fg
                                                        } else {
                                                            palette.muted
                                                        })
                                                        .small(),
                                                )
                                                .frame(false),
                                            )
                                            .clicked()
                                            && !active
                                        {
                                            action = Some(CoachAction::SelectCliTool(*tool));
                                        }
                                    }
                                });
                                ui.add_space(2.0);
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("model:").color(palette.muted).small());
                                    ui.add(
                                        TextEdit::singleline(&mut state.draft_cli_model)
                                            .hint_text("optional (tool default)")
                                            .desired_width(f32::INFINITY),
                                    );
                                });
                                ui.add_space(2.0);
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("bin:  ").color(palette.muted).small());
                                    if ui.small_button("[BROWSE]").clicked() {
                                        action = Some(CoachAction::BrowseCliBinary);
                                    }
                                    if !state.draft_cli_binary_override.trim().is_empty()
                                        && ui.small_button("[CLEAR]").clicked()
                                    {
                                        state.draft_cli_binary_override.clear();
                                        action = Some(CoachAction::ClearCliBinaryPath);
                                    }
                                    ui.add(
                                        TextEdit::singleline(&mut state.draft_cli_binary_override)
                                            .hint_text("auto-discover")
                                            .desired_width(f32::INFINITY),
                                    );
                                });
                                if let Some(probe) = state
                                    .cli_probe
                                    .as_ref()
                                    .filter(|p| p.tool == state.cli_tool)
                                {
                                    ui.add_space(2.0);
                                    let summary = if let Some(path) = &probe.binary_path {
                                        let mut parts = vec![path.display().to_string()];
                                        if let Some(ver) = &probe.version {
                                            parts.push(ver.clone());
                                        }
                                        if let Some(auth) = &probe.auth_summary {
                                            parts.push(auth.clone());
                                        }
                                        parts.join(" -- ")
                                    } else {
                                        "not found".to_string()
                                    };
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(summary).color(palette.muted).small(),
                                        )
                                        .wrap(),
                                    );
                                }
                                ui.add_space(2.0);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(cli_tool_help_note(state.cli_tool))
                                            .color(palette.muted)
                                            .small(),
                                    )
                                    .wrap(),
                                );
                                ui.add_space(3.0);
                                ui.horizontal_wrapped(|ui| {
                                    if ui.small_button("[SAVE & CHECK]").clicked() {
                                        let override_path = {
                                            let t = state.draft_cli_binary_override.trim();
                                            (!t.is_empty()).then(|| PathBuf::from(t))
                                        };
                                        state.config_open = false;
                                        action = Some(CoachAction::SaveCliConfig {
                                            tool: state.cli_tool,
                                            model: state.draft_cli_model.trim().to_string(),
                                            binary_path: override_path,
                                        });
                                    }
                                    if state.cli_cloud_opted_in
                                        && ui
                                            .small_button("[REVOKE CLI OPT-IN]")
                                            .on_hover_text(
                                                "Revoke CLI cloud/external permission until re-confirmed",
                                            )
                                            .clicked()
                                    {
                                        action = Some(CoachAction::RevokeCliCloudOptIn);
                                    }
                                });
                            }
                        }
                    });
                thin_hrule(ui, palette);
            }

            // Scrollable conversation body
            let input_height = 36.0;
            let body_height = (ui.available_height() - input_height - 2.0).max(80.0);

            ScrollArea::vertical()
                .id_salt("hipparchia_coach_scroll")
                .max_height(body_height)
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    egui::Frame::NONE
                        .inner_margin(Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            // Built-in engine status banners (confirm experimental download, downloading, starting, error, not downloaded)
                            if state.engine == CoachEngine::BuiltIn {
                                if let Some(confirm_id) =
                                    state.pending_download_confirm_model_id.clone()
                                {
                                    let model = resolve_builtin_model(Some(&confirm_id));
                                    egui::Frame::NONE
                                        .fill(palette.surface)
                                        .stroke(palette.strong_rule())
                                        .inner_margin(Margin::same(6))
                                        .show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!(
                                                        "Confirm download: {} ({})",
                                                        model.label,
                                                        format_bytes_compact(model.size_bytes)
                                                    ))
                                                    .color(palette.fg)
                                                    .strong()
                                                    .small(),
                                                )
                                                .wrap(),
                                            );
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!(
                                                        "Licence: {}. {}.",
                                                        model.license,
                                                        model.note.unwrap_or("Experimental model")
                                                    ))
                                                    .color(palette.muted)
                                                    .small(),
                                                )
                                                .wrap(),
                                            );
                                            ui.add_space(4.0);
                                            ui.horizontal_wrapped(|ui| {
                                                if ui.small_button("[CONFIRM DOWNLOAD]").clicked() {
                                                    state.pending_download_confirm_model_id = None;
                                                    action = Some(
                                                        CoachAction::DownloadBuiltinModel(
                                                            model.id.to_string(),
                                                        ),
                                                    );
                                                }
                                                if ui.small_button("[CANCEL]").clicked() {
                                                    state.pending_download_confirm_model_id = None;
                                                }
                                            });
                                        });
                                    ui.add_space(6.0);
                                }
                                if let Some(dl_id) = state.downloading_model_id.clone() {
                                    let model = resolve_builtin_model(Some(&dl_id));
                                    let frac = download_progress_fraction(
                                        state.download_bytes,
                                        state.download_total,
                                    );
                                    egui::Frame::NONE
                                        .fill(palette.surface)
                                        .stroke(palette.strong_rule())
                                        .inner_margin(Margin::same(6))
                                        .show(ui, |ui| {
                                            ui.set_min_width(ui.available_width());
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!(
                                                        "Downloading {} ({} / {}, {:.0}%)...",
                                                        model.label,
                                                        format_bytes_compact(state.download_bytes),
                                                        format_bytes_compact(state.download_total),
                                                        frac * 100.0
                                                    ))
                                                    .color(palette.fg)
                                                    .small(),
                                                )
                                                .wrap(),
                                            );
                                            ui.add_space(4.0);
                                            mono_progress_bar(ui, frac, palette);
                                            ui.add_space(4.0);
                                            if ui.small_button("[CANCEL DOWNLOAD]").clicked() {
                                                action = Some(CoachAction::CancelDownload);
                                            }
                                        });
                                    ui.add_space(6.0);
                                } else if let Some(err) = state.download_error.clone() {
                                    egui::Frame::NONE
                                        .fill(palette.surface)
                                        .stroke(palette.strong_rule())
                                        .inner_margin(Margin::same(6))
                                        .show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(err).color(palette.fg).small(),
                                                )
                                                .wrap(),
                                            );
                                            ui.add_space(4.0);
                                            ui.horizontal_wrapped(|ui| {
                                                if ui.small_button("[RETRY DOWNLOAD]").clicked() {
                                                    action = Some(
                                                        CoachAction::DownloadBuiltinModel(
                                                            state.builtin_model_id.clone(),
                                                        ),
                                                    );
                                                }
                                                if ui.small_button("[MY OWN SERVER]").clicked() {
                                                    action = Some(CoachAction::SwitchEngine(
                                                        CoachEngine::External,
                                                    ));
                                                }
                                            });
                                        });
                                    ui.add_space(6.0);
                                } else if state.sidecar_starting {
                                    let model =
                                        resolve_builtin_model(Some(&state.builtin_model_id));
                                    egui::Frame::NONE
                                        .fill(palette.surface)
                                        .stroke(palette.rule())
                                        .inner_margin(Margin::same(6))
                                        .show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!(
                                                        "Starting built-in engine ({})...",
                                                        model.label
                                                    ))
                                                    .color(palette.fg)
                                                    .small(),
                                                )
                                                .wrap(),
                                            );
                                        });
                                    ui.add_space(6.0);
                                } else if let Some(err) = state.sidecar_error.clone() {
                                    egui::Frame::NONE
                                        .fill(palette.surface)
                                        .stroke(palette.strong_rule())
                                        .inner_margin(Margin::same(6))
                                        .show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(err).color(palette.fg).small(),
                                                )
                                                .wrap(),
                                            );
                                            ui.add_space(4.0);
                                            ui.horizontal_wrapped(|ui| {
                                                if ui.small_button("[RETRY]").clicked() {
                                                    action =
                                                        Some(CoachAction::RetryBuiltInSidecar);
                                                }
                                                if ui
                                                    .small_button("[MY OWN SERVER]")
                                                    .on_hover_text(
                                                        "Switch to an external server you run yourself (Ollama, LM Studio, or llama-server)",
                                                    )
                                                    .clicked()
                                                {
                                                    action = Some(CoachAction::SwitchEngine(
                                                        CoachEngine::External,
                                                    ));
                                                }
                                            });
                                            ui.add_space(2.0);
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(
                                                        "[MY OWN SERVER] switches to an external server you run yourself (Ollama, LM Studio, or llama-server).",
                                                    )
                                                    .color(palette.muted)
                                                    .small(),
                                                )
                                                .wrap(),
                                            );
                                        });
                                    ui.add_space(6.0);
                                } else if !state.is_builtin_downloaded(&state.builtin_model_id) {
                                    let model =
                                        resolve_builtin_model(Some(&state.builtin_model_id));
                                    egui::Frame::NONE
                                        .fill(palette.surface)
                                        .stroke(palette.rule())
                                        .inner_margin(Margin::same(6))
                                        .show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(format!(
                                                        "{} ({}, {}) is not downloaded yet.",
                                                        model.label,
                                                        format_bytes_compact(model.size_bytes),
                                                        model.license
                                                    ))
                                                    .color(palette.fg)
                                                    .small(),
                                                )
                                                .wrap(),
                                            );
                                            if let Some(space) = &state.disk_space_check {
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(&space.summary_text)
                                                            .color(palette.muted)
                                                            .small(),
                                                    )
                                                    .wrap(),
                                                );
                                            }
                                            if let Some(ram_warn) = model_ram_warning(
                                                model,
                                                state.detected_system_ram_gb,
                                            ) {
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(ram_warn)
                                                            .color(palette.fg)
                                                            .small(),
                                                    )
                                                    .wrap(),
                                                );
                                            }
                                            ui.add_space(4.0);
                                            ui.horizontal_wrapped(|ui| {
                                                if ui.small_button("[DOWNLOAD MODEL]").clicked() {
                                                    if let Some(dl_act) =
                                                        state.request_model_download(model.id)
                                                    {
                                                        action = Some(dl_act);
                                                    }
                                                }
                                                if ui.small_button("[MODELS & ENGINE]").clicked() {
                                                    state.config_open = true;
                                                }
                                            });
                                        });
                                    ui.add_space(6.0);
                                }

                                if let Some(notice) = &state.sidecar_notice {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(format!("Note: {notice}"))
                                                .color(palette.muted)
                                                .small(),
                                        )
                                        .wrap(),
                                    );
                                    ui.add_space(4.0);
                                }
                            }

                            if state.engine == CoachEngine::External {
                                if let Some(pending) = state
                                    .pending_remote_confirm
                                    .as_ref()
                                    .filter(|p| !p.from_opt_in)
                                    .cloned()
                                {
                                    egui::Frame::NONE
                                        .fill(palette.surface)
                                        .stroke(palette.strong_rule())
                                        .inner_margin(Margin::same(6))
                                        .show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(remote_host_notice(
                                                        &pending.host_key,
                                                    ))
                                                    .color(palette.fg)
                                                    .strong()
                                                    .small(),
                                                )
                                                .wrap(),
                                            );
                                            ui.add_space(4.0);
                                            ui.horizontal_wrapped(|ui| {
                                                if ui.small_button("[CONFIRM & CONNECT]").clicked() {
                                                    state.pending_remote_confirm = None;
                                                    state.config_open = false;
                                                    action = Some(CoachAction::ConfirmRemoteHost {
                                                        host_key: pending.host_key,
                                                        endpoint: pending.endpoint,
                                                        model: pending.model,
                                                        cf_client_id: pending.cf_client_id,
                                                        cf_client_secret: pending.cf_client_secret,
                                                        from_opt_in: false,
                                                    });
                                                }
                                                if ui.small_button("[CANCEL]").clicked() {
                                                    action =
                                                        Some(CoachAction::CancelRemoteHostConfirm);
                                                }
                                            });
                                        });
                                    ui.add_space(6.0);
                                }
                            }

                            if state.engine == CoachEngine::CliAgent {
                                if !state.cli_cloud_opted_in {
                                    let notice = cli_cloud_opt_in_notice(
                                        state.cli_tool,
                                        (!state.cli_model.trim().is_empty())
                                            .then_some(state.cli_model.as_str()),
                                    );
                                    egui::Frame::NONE
                                        .fill(palette.surface)
                                        .stroke(palette.strong_rule())
                                        .inner_margin(Margin::same(6))
                                        .show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&notice.title)
                                                        .color(palette.fg)
                                                        .strong()
                                                        .small(),
                                                )
                                                .wrap(),
                                            );
                                            ui.add_space(2.0);
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&notice.intro)
                                                        .color(palette.muted)
                                                        .small(),
                                                )
                                                .wrap(),
                                            );
                                            for bullet in &notice.bullets {
                                                ui.add_space(2.0);
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(format!("- {bullet}"))
                                                            .color(palette.muted)
                                                            .small(),
                                                    )
                                                    .wrap(),
                                                );
                                            }
                                            if let Some(untested) = notice.untested_note {
                                                ui.add_space(3.0);
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(untested)
                                                            .color(palette.fg)
                                                            .small(),
                                                    )
                                                    .wrap(),
                                                );
                                            }
                                            ui.add_space(5.0);
                                            ui.horizontal_wrapped(|ui| {
                                                if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new(
                                                                "[I UNDERSTAND -- ENABLE CLI AGENT]",
                                                            )
                                                            .strong()
                                                            .small(),
                                                        )
                                                        .stroke(palette.strong_rule()),
                                                    )
                                                    .clicked()
                                                {
                                                    action =
                                                        Some(CoachAction::ConfirmCliCloudOptIn);
                                                }
                                                if ui.small_button("[CONFIGURE]").clicked() {
                                                    state.config_open = true;
                                                }
                                            });
                                        });
                                    ui.add_space(6.0);
                                } else if state.cli_probing {
                                    egui::Frame::NONE
                                        .fill(palette.surface)
                                        .stroke(palette.rule())
                                        .inner_margin(Margin::same(6))
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new(format!(
                                                    "Checking {} installation and sign-in...",
                                                    state.cli_tool.display_name()
                                                ))
                                                .color(palette.fg)
                                                .small(),
                                            );
                                        });
                                    ui.add_space(6.0);
                                } else if let Some(probe) = state
                                    .cli_probe
                                    .as_ref()
                                    .filter(|p| p.tool == state.cli_tool)
                                    .cloned()
                                {
                                    match probe.state {
                                        CliProbeState::NotInstalled => {
                                            egui::Frame::NONE
                                                .fill(palette.surface)
                                                .stroke(palette.strong_rule())
                                                .inner_margin(Margin::same(6))
                                                .show(ui, |ui| {
                                                    ui.add(
                                                        egui::Label::new(
                                                            RichText::new(format!(
                                                                "{} was not found on this computer. {}",
                                                                state.cli_tool.display_name(),
                                                                cli_install_hint(state.cli_tool)
                                                            ))
                                                            .color(palette.fg)
                                                            .small(),
                                                        )
                                                        .wrap(),
                                                    );
                                                    ui.add_space(4.0);
                                                    ui.horizontal_wrapped(|ui| {
                                                        if ui.small_button("[BROWSE]").clicked() {
                                                            action =
                                                                Some(CoachAction::BrowseCliBinary);
                                                        }
                                                        if ui.small_button("[RETRY]").clicked() {
                                                            action =
                                                                Some(CoachAction::RefreshCliProbe);
                                                        }
                                                    });
                                                });
                                            ui.add_space(6.0);
                                        }
                                        CliProbeState::NotLoggedIn {
                                            command_hint,
                                            detail,
                                        } => {
                                            egui::Frame::NONE
                                                .fill(palette.surface)
                                                .stroke(palette.strong_rule())
                                                .inner_margin(Margin::same(6))
                                                .show(ui, |ui| {
                                                    ui.add(
                                                        egui::Label::new(
                                                            RichText::new(format!(
                                                                "{} is not signed in. {command_hint}",
                                                                state.cli_tool.display_name()
                                                            ))
                                                            .color(palette.fg)
                                                            .small(),
                                                        )
                                                        .wrap(),
                                                    );
                                                    if !detail.is_empty() {
                                                        ui.add_space(2.0);
                                                        egui::CollapsingHeader::new(
                                                            RichText::new("[DETAILS]")
                                                                .color(palette.muted)
                                                                .small(),
                                                        )
                                                        .id_salt("coach_cli_auth_details")
                                                        .default_open(false)
                                                        .show(ui, |ui| {
                                                            ui.add(
                                                                egui::Label::new(
                                                                    RichText::new(&detail)
                                                                        .color(palette.muted)
                                                                        .small(),
                                                                )
                                                                .wrap(),
                                                            );
                                                        });
                                                    }
                                                    ui.add_space(4.0);
                                                    if ui.small_button("[RETRY]").clicked() {
                                                        action = Some(CoachAction::RefreshCliProbe);
                                                    }
                                                });
                                            ui.add_space(6.0);
                                        }
                                        CliProbeState::Failed { detail } => {
                                            egui::Frame::NONE
                                                .fill(palette.surface)
                                                .stroke(palette.strong_rule())
                                                .inner_margin(Margin::same(6))
                                                .show(ui, |ui| {
                                                    ui.add(
                                                        egui::Label::new(
                                                            RichText::new(format!(
                                                                "Could not probe {}: {detail}",
                                                                state.cli_tool.display_name()
                                                            ))
                                                            .color(palette.fg)
                                                            .small(),
                                                        )
                                                        .wrap(),
                                                    );
                                                    ui.add_space(4.0);
                                                    ui.horizontal_wrapped(|ui| {
                                                        if ui.small_button("[RETRY]").clicked() {
                                                            action =
                                                                Some(CoachAction::RefreshCliProbe);
                                                        }
                                                        if ui.small_button("[BROWSE]").clicked() {
                                                            action =
                                                                Some(CoachAction::BrowseCliBinary);
                                                        }
                                                    });
                                                });
                                            ui.add_space(6.0);
                                        }
                                        CliProbeState::Ready => {}
                                    }
                                }
                                if state.cli_tool == CliAgentTool::OpenCode
                                    && is_opencode_free_model(&state.cli_model)
                                {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(
                                                "Note: OpenCode Zen free models retain data (opencode.ai/docs/zen).",
                                            )
                                            .color(palette.muted)
                                            .small(),
                                        )
                                        .wrap(),
                                    );
                                    ui.add_space(4.0);
                                } else if state.cli_tool == CliAgentTool::MistralVibe {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(
                                                "Note: Mistral Vibe adapter is untested against the real `vibe` binary.",
                                            )
                                            .color(palette.muted)
                                            .small(),
                                        )
                                        .wrap(),
                                    );
                                    ui.add_space(4.0);
                                }
                            }

                            if let Some(err) = &state.server_error {
                                let formatted = format_coach_error(err, state.engine);
                                egui::Frame::NONE
                                    .fill(palette.surface)
                                    .stroke(palette.strong_rule())
                                    .inner_margin(Margin::same(6))
                                    .show(ui, |ui| {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&formatted.summary)
                                                    .color(palette.fg)
                                                    .small(),
                                            )
                                            .wrap(),
                                        );
                                        if let Some(details) = &formatted.details {
                                            ui.add_space(3.0);
                                            egui::CollapsingHeader::new(
                                                RichText::new("[DETAILS]")
                                                    .color(palette.muted)
                                                    .small(),
                                            )
                                            .id_salt("coach_error_details")
                                            .default_open(false)
                                            .show(ui, |ui| {
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(details)
                                                            .color(palette.muted)
                                                            .small(),
                                                    )
                                                    .wrap()
                                                    .selectable(true),
                                                );
                                            });
                                        }
                                        ui.add_space(4.0);
                                        ui.horizontal_wrapped(|ui| {
                                            if state.engine == CoachEngine::External {
                                                if ui.small_button("[RETRY]").clicked() {
                                                    action =
                                                        Some(CoachAction::RefreshExternalModels);
                                                }
                                            } else if state.engine == CoachEngine::CliAgent {
                                                if ui.small_button("[RETRY]").clicked() {
                                                    action = Some(CoachAction::RefreshCliProbe);
                                                }
                                            } else if ui.small_button("[RETRY ENGINE]").clicked() {
                                                action = Some(CoachAction::RetryBuiltInSidecar);
                                            }
                                            if ui.small_button("[CONFIGURE]").clicked() {
                                                state.config_open = true;
                                                state.draft_endpoint = state.endpoint.clone();
                                                state.draft_model = state.model.clone();
                                                state.draft_cf_access_client_id =
                                                    state.cf_access_client_id.clone();
                                                state.draft_cf_access_client_secret =
                                                    state.cf_access_client_secret.clone();
                                            }
                                        });
                                    });
                                ui.add_space(6.0);
                            }

                            let turns_snapshot: Vec<CoachTurn> = state.current_turns().to_vec();
                            if turns_snapshot.is_empty() && !state.streaming {
                                let intro = match state.mode {
                                    CoachMode::Hint => {
                                        "HINT mode: short nudge + reference link (no full code).\nClick [EXPLAIN] on any problem below, or ask about your sketch."
                                    }
                                    CoachMode::Explain => {
                                        "EXPLAIN mode: beginner-friendly prose explanation of errors and Hipparchia APIs.\nClick [EXPLAIN] on any problem below, or ask a question."
                                    }
                                    CoachMode::Code if state.agent_mode_effective() => {
                                        "CODE + AGENT: the agent reads your sketch, checks the docs and compiles its own edit through Hipparchia's tools (no shell, files or web). You review the diff, then [APPLY] or [REJECT]."
                                    }
                                    CoachMode::Code => {
                                        "CODE mode: suggests a minimal fix, shows changed lines, and compiles with rustc before [APPLY] appears."
                                    }
                                    CoachMode::Ask => {
                                        "Ask a question about your sketch, or choose [HINT], [EXPLAIN], or [CODE]."
                                    }
                                };
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(intro).color(palette.muted).small(),
                                    )
                                    .wrap(),
                                );
                            } else {
                                let sidecar_running = state.sidecar_endpoint.is_some();
                                let retry_disabled = state.streaming
                                    || state.sidecar_starting
                                    || state.downloading_model_id.is_some();
                                for (t_idx, turn) in turns_snapshot.iter().enumerate() {
                                    if t_idx > 0 {
                                        ui.add_space(6.0);
                                        thin_hrule(ui, palette);
                                        ui.add_space(6.0);
                                    }
                                    render_coach_turn(
                                        ui,
                                        turn,
                                        read_only_doc,
                                        syntax_enabled,
                                        sidecar_running,
                                        retry_disabled,
                                        palette,
                                        &mut action,
                                    );
                                }
                            }
                        });
                });

            thin_hrule(ui, palette);

            egui::Frame::NONE
                .inner_margin(Margin::symmetric(6, 5))
                .show(ui, |ui| {
                    // Place the action button ([STOP] / [ASK]) first on the right so the
                    // single-line TextEdit takes only the exact remaining width and can never
                    // push the resizable right Panel wider while streaming.
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let ready = state.is_chat_ready();
                        let mut submit_clicked = false;
                        if state.streaming {
                            if ui.button("[STOP]").clicked() {
                                action = Some(CoachAction::CancelRequest);
                            }
                        } else if ui.add_enabled(ready, egui::Button::new("[ASK]")).clicked() {
                            submit_clicked = true;
                        }

                        let hint = if ready {
                            "Ask about your sketch..."
                        } else if state.engine == CoachEngine::External {
                            "Confirm remote server above first..."
                        } else {
                            "Waiting for local engine..."
                        };
                        let avail = ui.available_width().max(24.0);
                        let resp = ui.add_enabled(
                            ready || state.streaming,
                            TextEdit::singleline(&mut state.question_input)
                                .hint_text(hint)
                                .desired_width(avail),
                        );
                        let enter_pressed =
                            ready && resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));

                        if !state.streaming && (submit_clicked || enter_pressed) {
                            let q = std::mem::take(&mut state.question_input);
                            action = Some(CoachAction::SubmitQuestion(q));
                        }
                    });
                });
        });

    action
}

/// Hover text for the `[AGENT]` toggle.
pub fn agent_mode_hover_text(tool: CliAgentTool) -> String {
    if tool.supports_agent_mode() {
        format!(
            "Agent mode: [CODE] lets {} change your sketch, but only through Hipparchia's own tools \
             (read the sketch, check docs, compile, propose an edit). It has no shell, no file and \
             no web access. You review a diff and click [APPLY]; Cmd/Ctrl+Z undoes it. Your sketch \
             is sent to the provider like in chat.",
            tool.display_name()
        )
    } else {
        format!(
            "{} stays chat-only: Hipparchia cannot give it only Hipparchia's tools without changing \
             your own Vibe configuration. Choose Claude Code or OpenCode for agent mode.",
            tool.display_name()
        )
    }
}

/// `[AGENT]` toggle in the CLI Agent status bar (only drawn for the CLI Agent engine,
/// so it is hidden whenever the Coach is hidden, including `ai=off`).
fn agent_mode_toggle(
    ui: &mut egui::Ui,
    state: &CoachPaneState,
    palette: MonoPalette,
    action: &mut Option<CoachAction>,
) {
    let supported = state.cli_tool.supports_agent_mode();
    let on = state.cli_agent_mode && supported;
    let label = if on { "[AGENT*]" } else { "[AGENT]" };
    let color = if on { palette.fg } else { palette.muted };
    let response = ui
        .add_enabled(
            supported && !state.streaming,
            egui::Button::new(RichText::new(label).color(color).small()).frame(false),
        )
        .on_hover_text(agent_mode_hover_text(state.cli_tool))
        .on_disabled_hover_text(agent_mode_hover_text(state.cli_tool));
    if response.clicked() {
        *action = Some(CoachAction::SetCliAgentMode(!state.cli_agent_mode));
    }
}

/// Records the end of an agent edit turn on `turn`.
///
/// A staged edit that builds becomes [`CodeVerifyResult::Verified`] (diff + `[APPLY]`);
/// one that does not build becomes [`CodeVerifyResult::NoBuildingFix`] with the compiler
/// messages, the same gate as CODE mode, so it can never be applied. Never touches the
/// editor buffer.
pub fn apply_agent_outcome(
    turn: &mut CoachTurn,
    full_text: String,
    staged: Option<StagedEdit>,
    original_source: &str,
) {
    turn.streaming = false;
    turn.verifying_code = false;
    if !full_text.is_empty() {
        turn.raw_response = full_text;
    }
    let agent = turn.agent.get_or_insert_with(AgentTurnState::default);
    agent.base_source = original_source.to_string();
    match staged {
        Some(edit) => {
            agent.proposed_edit = true;
            agent.edit_summary = edit.summary.clone();
            let mut prose_source = turn.raw_response.clone();
            if prose_source.trim().is_empty() {
                prose_source = edit.summary.clone();
            }
            let mut code = edit.source;
            if !code.ends_with('\n') {
                code.push('\n');
            }
            turn.code_diff = Some(format_code_diff_summary(
                &prose_source,
                original_source,
                &code,
                2,
            ));
            turn.code_verify = Some(if edit.check.builds {
                CodeVerifyResult::Verified { code }
            } else {
                CodeVerifyResult::NoBuildingFix {
                    reason: edit.check.failure_text(6),
                }
            });
        }
        None => {
            agent.proposed_edit = false;
            turn.code_diff = None;
            turn.code_verify = None;
        }
    }
    turn.sync_derived();
}

/// Marks an agent edit turn as cancelled: nothing was staged for review.
pub fn mark_agent_turn_cancelled(turn: &mut CoachTurn) {
    if let Some(agent) = turn.agent.as_mut() {
        agent.cancelled = true;
        agent.proposed_edit = false;
        turn.code_diff = None;
        turn.code_verify = None;
    }
}

/// The staged code of an agent turn when it can still be applied: it builds and the user
/// has not applied or rejected it yet.
pub fn agent_edit_applicable_code(turn: &CoachTurn) -> Option<String> {
    let agent = turn.agent.as_ref()?;
    if agent.resolution.is_some() || agent.cancelled {
        return None;
    }
    match &turn.code_verify {
        Some(CodeVerifyResult::Verified { code }) => Some(code.clone()),
        _ => None,
    }
}

/// Review bar for an agent edit turn: `[APPLY]` / `[REJECT]` for an edit that builds,
/// compiler messages (and no `[APPLY]`) for one that does not.
fn render_agent_edit_gate(
    ui: &mut egui::Ui,
    turn: &CoachTurn,
    agent: &AgentTurnState,
    read_only_doc: bool,
    palette: MonoPalette,
    action: &mut Option<CoachAction>,
) {
    if turn.streaming {
        return;
    }
    let small = |text: &str, color: egui::Color32| {
        egui::Label::new(RichText::new(text).color(color).small()).wrap()
    };
    if agent.cancelled {
        ui.add_space(5.0);
        ui.add(small("Cancelled. Nothing was changed.", palette.muted));
        return;
    }
    if turn.error.is_some() {
        return;
    }
    let Some(verify) = &turn.code_verify else {
        ui.add_space(5.0);
        ui.add(small(
            "No edit proposed. Your sketch is unchanged.",
            palette.muted,
        ));
        return;
    };
    ui.add_space(5.0);
    match verify {
        CodeVerifyResult::Verified { .. } => {
            egui::Frame::NONE
                .fill(palette.surface)
                .stroke(palette.strong_rule())
                .inner_margin(Margin::symmetric(6, 4))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("[BUILDS OK]")
                                .color(palette.fg)
                                .strong()
                                .small(),
                        );
                        match agent.resolution {
                            Some(AgentEditResolution::Applied) => {
                                ui.label(
                                    RichText::new("Applied. Cmd/Ctrl+Z restores the previous code.")
                                        .color(palette.muted)
                                        .small(),
                                );
                            }
                            Some(AgentEditResolution::Rejected) => {
                                ui.label(
                                    RichText::new("Rejected. Your sketch is unchanged.")
                                        .color(palette.muted)
                                        .small(),
                                );
                            }
                            Some(AgentEditResolution::Stale) => {
                                ui.label(
                                    RichText::new(
                                        "Not applied: the sketch changed after the agent read it. Ask again.",
                                    )
                                    .color(palette.muted)
                                    .small(),
                                );
                            }
                            None => {
                                if read_only_doc {
                                    ui.label(
                                        RichText::new("Read-only example ([DUP] first)")
                                            .color(palette.muted)
                                            .small(),
                                    );
                                } else if ui.button(RichText::new("[APPLY]").strong()).clicked() {
                                    *action = Some(CoachAction::ApplyAgentEdit(turn.id));
                                }
                                if ui.button(RichText::new("[REJECT]")).clicked() {
                                    *action = Some(CoachAction::RejectAgentEdit(turn.id));
                                }
                            }
                        }
                    });
                });
        }
        CodeVerifyResult::NoBuildingFix { reason } => {
            egui::Frame::NONE
                .fill(palette.surface)
                .stroke(palette.rule())
                .inner_margin(Margin::symmetric(6, 4))
                .show(ui, |ui| {
                    ui.add(small(
                        "The proposed edit does not build, so it cannot be applied.",
                        palette.fg,
                    ));
                    ui.add(small(reason, palette.muted));
                });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_coach_turn(
    ui: &mut egui::Ui,
    turn: &CoachTurn,
    read_only_doc: bool,
    syntax_enabled: bool,
    sidecar_running: bool,
    retry_disabled: bool,
    palette: MonoPalette,
    action: &mut Option<CoachAction>,
) {
    // 1. User message row (monochrome surface + crisp 2px left border)
    let user_resp = egui::Frame::NONE
        .fill(palette.surface)
        .inner_margin(Margin {
            left: 8,
            right: 6,
            top: 4,
            bottom: 4,
        })
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            let mut job = LayoutJob::default();
            job.append(
                "> ",
                0.0,
                TextFormat {
                    font_id: FontId::monospace(FONT_SIZE),
                    color: palette.muted,
                    ..Default::default()
                },
            );
            job.append(
                &turn.user_label,
                0.0,
                TextFormat {
                    font_id: FontId::monospace(FONT_SIZE),
                    color: palette.fg,
                    ..Default::default()
                },
            );
            ui.add(egui::Label::new(job).wrap().selectable(true));
        });
    let r = user_resp.response.rect;
    ui.painter().line_segment(
        [
            egui::pos2(r.left() + 1.0, r.top()),
            egui::pos2(r.left() + 1.0, r.bottom()),
        ],
        egui::Stroke::new(2.0, palette.fg),
    );

    ui.add_space(5.0);

    // 2. Collapsed [THOUGHTS] toggle when non-empty and closed/finished (off by default)
    if !turn.is_thinking && !turn.thoughts.is_empty() {
        egui::CollapsingHeader::new(RichText::new("[THOUGHTS]").color(palette.muted).small())
            .id_salt(("coach_thoughts", turn.id))
            .default_open(false)
            .show(ui, |ui| {
                egui::Frame::NONE
                    .fill(palette.surface)
                    .stroke(palette.rule())
                    .inner_margin(Margin::same(5))
                    .show(ui, |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(&turn.thoughts).color(palette.muted).small(),
                            )
                            .wrap()
                            .selectable(true),
                        );
                    });
            });
        ui.add_space(4.0);
    }

    // 3. Thinking placeholder while streaming inside an unclosed <think>
    if turn.streaming && turn.is_thinking && turn.answer_text.is_empty() {
        ui.label(RichText::new("Thinking...").color(palette.muted).small());
    }

    // 3b. Agent edit turns: live tool-activity lines.
    if let Some(agent) = &turn.agent {
        if agent.activity.is_empty() && turn.streaming {
            ui.label(
                RichText::new("AGENT: starting (Hipparchia tools only)...")
                    .color(palette.muted)
                    .monospace()
                    .small(),
            );
        }
        for line in &agent.activity {
            ui.add(
                egui::Label::new(
                    RichText::new(format!("- {line}"))
                        .color(palette.muted)
                        .monospace()
                        .small(),
                )
                .wrap(),
            );
        }
        if !agent.activity.is_empty() || turn.streaming {
            ui.add_space(4.0);
        }
    }

    // 4. Formatted Markdown body (cached blocks, zero per-frame re-parsing)
    if !turn.parsed_blocks.is_empty() {
        render_markdown_blocks(ui, turn.id, &turn.parsed_blocks, syntax_enabled, palette);
    }

    // 5. CODE mode monochrome unified diff hunks
    if turn.mode == CoachMode::Code {
        if let Some(diff) = &turn.code_diff {
            if !turn.parsed_blocks.is_empty() {
                ui.add_space(5.0);
            }
            egui::Frame::NONE
                .fill(palette.bg)
                .stroke(palette.rule())
                .inner_margin(Margin::same(6))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    if diff.hunks.is_empty() {
                        ui.label(
                            RichText::new("(No lines changed.)")
                                .color(palette.muted)
                                .small(),
                        );
                    } else {
                        for (h_idx, hunk) in diff.hunks.iter().enumerate() {
                            if h_idx > 0 {
                                ui.add_space(4.0);
                            }
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&hunk.header)
                                        .color(palette.muted)
                                        .monospace()
                                        .small(),
                                )
                                .wrap()
                                .selectable(true),
                            );
                            for line in &hunk.lines {
                                let (prefix, color, strong, bg) = match line.kind {
                                    DiffLineKind::Add => {
                                        ('+', palette.fg, true, Some(palette.surface))
                                    }
                                    DiffLineKind::Del => {
                                        ('-', palette.muted, false, Some(palette.surface))
                                    }
                                    DiffLineKind::Context => (' ', palette.muted, false, None),
                                };
                                let mut rt = RichText::new(format!("{prefix}{}", line.text))
                                    .color(color)
                                    .monospace()
                                    .small();
                                if strong {
                                    rt = rt.strong();
                                }
                                if let Some(fill) = bg {
                                    rt = rt.background_color(fill);
                                }
                                ui.add(egui::Label::new(rt).wrap().selectable(true));
                            }
                        }
                    }
                });
        }
    }

    // 6. Per-turn error box with collapsible [DETAILS] and working retry button
    if let Some(err) = &turn.error {
        ui.add_space(4.0);
        let formatted = format_coach_error(err, turn.engine);
        egui::Frame::NONE
            .fill(palette.surface)
            .stroke(palette.strong_rule())
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.add(
                    egui::Label::new(RichText::new(&formatted.summary).color(palette.fg).small())
                        .wrap(),
                );
                if let Some(details) = &formatted.details {
                    ui.add_space(3.0);
                    egui::CollapsingHeader::new(
                        RichText::new("[DETAILS]").color(palette.muted).small(),
                    )
                    .id_salt(("coach_turn_error_details", turn.id))
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.add(
                            egui::Label::new(RichText::new(details).color(palette.muted).small())
                                .wrap()
                                .selectable(true),
                        );
                    });
                }
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| match turn.engine {
                    CoachEngine::BuiltIn => {
                        let show_retry_engine =
                            !sidecar_running || formatted.summary.contains("[RETRY ENGINE]");
                        if show_retry_engine
                            && ui
                                .add_enabled(
                                    !retry_disabled,
                                    egui::Button::new(RichText::new("[RETRY ENGINE]").small()),
                                )
                                .clicked()
                        {
                            *action = Some(CoachAction::RetryBuiltInSidecar);
                        }
                        if sidecar_running
                            && ui
                                .add_enabled(
                                    !retry_disabled,
                                    egui::Button::new(RichText::new("[RETRY]").small()),
                                )
                                .clicked()
                        {
                            *action = Some(CoachAction::RetryTurn(turn.id));
                        }
                    }
                    CoachEngine::External | CoachEngine::CliAgent => {
                        if ui
                            .add_enabled(
                                !retry_disabled,
                                egui::Button::new(RichText::new("[RETRY]").small()),
                            )
                            .clicked()
                        {
                            *action = Some(CoachAction::RetryTurn(turn.id));
                        }
                    }
                });
            });
    }

    if turn.streaming && !turn.is_thinking {
        ui.add_space(3.0);
        ui.label(RichText::new("...").color(palette.muted).small());
    }

    // 7. Reference links retrieved via BM25
    if !turn.retrieved_docs.is_empty() {
        ui.add_space(5.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("REF:").color(palette.muted).small());
            for doc in &turn.retrieved_docs {
                ui.hyperlink_to(
                    RichText::new(format!("[{}]", doc.title))
                        .color(palette.fg)
                        .small(),
                    doc.url,
                );
            }
        });
    }

    // 8. CODE mode compile gate status & [APPLY] button
    if let Some(agent) = &turn.agent {
        render_agent_edit_gate(ui, turn, agent, read_only_doc, palette, action);
    } else if turn.mode == CoachMode::Code {
        if turn.verifying_code {
            ui.add_space(5.0);
            egui::Frame::NONE
                .fill(palette.surface)
                .stroke(palette.rule())
                .inner_margin(Margin::symmetric(6, 4))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("[VERIFYING FIX WITH RUSTC...]")
                            .color(palette.muted)
                            .small(),
                    );
                });
        } else if let Some(verify) = &turn.code_verify {
            ui.add_space(5.0);
            match verify {
                CodeVerifyResult::Verified { code } => {
                    egui::Frame::NONE
                        .fill(palette.surface)
                        .stroke(palette.strong_rule())
                        .inner_margin(Margin::symmetric(6, 4))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new("[BUILDS OK]")
                                        .color(palette.fg)
                                        .strong()
                                        .small(),
                                );
                                if read_only_doc {
                                    ui.label(
                                        RichText::new("Read-only example ([DUP] first)")
                                            .color(palette.muted)
                                            .small(),
                                    );
                                } else if ui.button(RichText::new("[APPLY]").strong()).clicked() {
                                    *action = Some(CoachAction::ApplyVerifiedCode(code.clone()));
                                }
                            });
                        });
                }
                CodeVerifyResult::NoBuildingFix { reason } => {
                    egui::Frame::NONE
                        .fill(palette.surface)
                        .stroke(palette.rule())
                        .inner_margin(Margin::symmetric(6, 4))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("No building fix was found.")
                                    .color(palette.fg)
                                    .small(),
                            );
                            ui.add(
                                egui::Label::new(
                                    RichText::new(reason).color(palette.muted).small(),
                                )
                                .wrap(),
                            );
                        });
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct InlineStyle {
    bold: bool,
    italic: bool,
    base_size: f32,
}

fn inlines_contain_link(inlines: &[MdInline]) -> bool {
    inlines.iter().any(|node| match node {
        MdInline::Link { .. } => true,
        MdInline::Bold(children) | MdInline::Italic(children) => inlines_contain_link(children),
        MdInline::Text(_) | MdInline::Code(_) => false,
    })
}

fn append_inlines_to_job(
    job: &mut LayoutJob,
    inlines: &[MdInline],
    style: InlineStyle,
    palette: MonoPalette,
) {
    for node in inlines {
        match node {
            MdInline::Text(t) => {
                let size = if style.bold {
                    style.base_size + 0.5
                } else {
                    style.base_size
                };
                job.append(
                    t,
                    0.0,
                    TextFormat {
                        font_id: FontId::monospace(size),
                        color: palette.fg,
                        italics: style.italic,
                        ..Default::default()
                    },
                );
            }
            MdInline::Code(code) => {
                job.append(
                    code,
                    0.0,
                    TextFormat {
                        font_id: FontId::monospace(SMALL_FONT_SIZE),
                        color: palette.fg,
                        background: palette.surface,
                        ..Default::default()
                    },
                );
            }
            MdInline::Bold(children) => {
                append_inlines_to_job(
                    job,
                    children,
                    InlineStyle {
                        bold: true,
                        ..style
                    },
                    palette,
                );
            }
            MdInline::Italic(children) => {
                append_inlines_to_job(
                    job,
                    children,
                    InlineStyle {
                        italic: true,
                        ..style
                    },
                    palette,
                );
            }
            MdInline::Link { label, .. } => {
                job.append(
                    label,
                    0.0,
                    TextFormat {
                        font_id: FontId::monospace(style.base_size),
                        color: palette.fg,
                        underline: egui::Stroke::new(1.0, palette.fg),
                        ..Default::default()
                    },
                );
            }
        }
    }
}

fn render_inline_nodes(
    ui: &mut egui::Ui,
    inlines: &[MdInline],
    style: InlineStyle,
    palette: MonoPalette,
) {
    if !inlines_contain_link(inlines) {
        let mut job = LayoutJob::default();
        append_inlines_to_job(&mut job, inlines, style, palette);
        ui.add(egui::Label::new(job).wrap().selectable(true));
        return;
    }

    // Contains one or more clickable links: lay out inline spans + clickable hyperlinks.
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        let mut pending = LayoutJob::default();
        let flush_pending = |ui: &mut egui::Ui, pending: &mut LayoutJob| {
            if !pending.is_empty() {
                let job = std::mem::take(pending);
                ui.add(egui::Label::new(job).wrap().selectable(true));
            }
        };

        for node in inlines {
            match node {
                MdInline::Link { label, url } => {
                    flush_pending(ui, &mut pending);
                    ui.hyperlink_to(
                        RichText::new(label)
                            .color(palette.fg)
                            .underline()
                            .size(style.base_size),
                        url,
                    );
                }
                other => {
                    append_inlines_to_job(
                        &mut pending,
                        std::slice::from_ref(other),
                        style,
                        palette,
                    );
                }
            }
        }
        flush_pending(ui, &mut pending);
    });
}

fn render_markdown_blocks(
    ui: &mut egui::Ui,
    turn_id: u64,
    blocks: &[MdBlock],
    syntax_enabled: bool,
    palette: MonoPalette,
) {
    for (b_idx, block) in blocks.iter().enumerate() {
        if b_idx > 0 {
            ui.add_space(5.0);
        }
        match block {
            MdBlock::Heading { inlines, .. } => {
                render_inline_nodes(
                    ui,
                    inlines,
                    InlineStyle {
                        bold: true,
                        italic: false,
                        base_size: FONT_SIZE + 1.0,
                    },
                    palette,
                );
            }
            MdBlock::Paragraph(inlines) => {
                render_inline_nodes(
                    ui,
                    inlines,
                    InlineStyle {
                        bold: false,
                        italic: false,
                        base_size: FONT_SIZE,
                    },
                    palette,
                );
            }
            MdBlock::BulletList(items) => {
                for item in items {
                    ui.horizontal_top(|ui| {
                        ui.add_space(4.0);
                        ui.label(RichText::new("-").color(palette.muted));
                        ui.vertical(|ui| {
                            render_inline_nodes(
                                ui,
                                item,
                                InlineStyle {
                                    bold: false,
                                    italic: false,
                                    base_size: FONT_SIZE,
                                },
                                palette,
                            );
                        });
                    });
                }
            }
            MdBlock::OrderedList(items) => {
                for item in items {
                    ui.horizontal_top(|ui| {
                        ui.add_space(4.0);
                        ui.label(RichText::new(format!("{}.", item.num)).color(palette.muted));
                        ui.vertical(|ui| {
                            render_inline_nodes(
                                ui,
                                &item.inlines,
                                InlineStyle {
                                    bold: false,
                                    italic: false,
                                    base_size: FONT_SIZE,
                                },
                                palette,
                            );
                        });
                    });
                }
            }
            MdBlock::CodeBlock { lang, code, .. } => {
                egui::Frame::NONE
                    .fill(palette.surface)
                    .stroke(palette.rule())
                    .inner_margin(Margin::same(6))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        if !lang.is_empty() {
                            ui.label(RichText::new(lang).color(palette.muted).small());
                            thin_hrule(ui, palette);
                            ui.add_space(3.0);
                        }
                        ScrollArea::horizontal()
                            .id_salt(("coach_code_block", turn_id, b_idx))
                            .show(ui, |ui| {
                                let job = build_code_block_layout_job(
                                    code,
                                    lang,
                                    palette,
                                    syntax_enabled,
                                    SMALL_FONT_SIZE,
                                );
                                ui.add(egui::Label::new(job).selectable(true));
                            });
                    });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_llama_probe_error_disables_builtin_and_surfaces_reason() {
        let mut state = CoachPaneState::default();
        assert!(state
            .bundled_llama_unavailable_reason()
            .contains("not found"));

        state.bundled_llama_path = Some(PathBuf::from("/opt/hipparchia/llama/llama-server"));
        assert!(state.has_bundled_llama());

        state.bundled_llama_error = Some(
            "Built-in engine cannot run on this system: missing libgomp.so.1. Install libgomp1, or choose My own server."
                .to_string(),
        );
        assert!(!state.has_bundled_llama());
        assert!(state
            .bundled_llama_unavailable_reason()
            .contains("libgomp.so.1"));
    }

    #[test]
    fn coach_pane_state_tracks_engine_switch_and_readiness() {
        let mut state = CoachPaneState::default();
        // Default dev build without bundled binary: External engine.
        assert!(!state.has_bundled_llama());
        assert_eq!(state.engine, CoachEngine::External);
        assert_eq!(state.active_chat_endpoint(), Some(DEFAULT_COACH_ENDPOINT));
        assert_eq!(state.active_chat_model(), DEFAULT_COACH_MODEL);
        assert!(state.is_chat_ready());

        // Switching to BuiltIn when bundled binary is present:
        state.bundled_llama_path =
            Some(PathBuf::from("/app/Contents/Resources/llama/llama-server"));
        state.engine = CoachEngine::BuiltIn;
        assert!(state.has_bundled_llama());
        assert_eq!(state.active_chat_endpoint(), None);
        assert!(!state.is_chat_ready());

        // Once sidecar is up on loopback, built-in engine is ready with its own endpoint & model ID.
        state.sidecar_endpoint = Some("http://127.0.0.1:45678/v1".to_string());
        state.sidecar_context_size = Some(4096);
        state.builtin_model_id = "qwen2.5-coder-0.5b".to_string();
        assert_eq!(
            state.active_chat_endpoint(),
            Some("http://127.0.0.1:45678/v1")
        );
        assert_eq!(state.active_chat_model(), "qwen2.5-coder-0.5b");
        assert_eq!(state.active_context_window(), 4096);
        assert!(state.is_chat_ready());
        // If sidecar started with a custom context size, active_context_window tracks it.
        state.sidecar_context_size = Some(8192);
        assert_eq!(state.active_context_window(), 8192);
        state.sidecar_context_size = Some(4096);

        // While downloading or starting, built-in engine is not ready for chat.
        state.sidecar_starting = true;
        assert!(!state.is_chat_ready());
        state.sidecar_starting = false;
        state.downloading_model_id = Some("qwen3.5-2b".to_string());
        assert!(!state.is_chat_ready());

        // Switching back to External immediately restores external endpoint & model.
        state.engine = CoachEngine::External;
        assert_eq!(state.active_chat_endpoint(), Some(DEFAULT_COACH_ENDPOINT));
        assert_eq!(state.active_chat_model(), DEFAULT_COACH_MODEL);
        assert!(state.is_chat_ready());
    }

    #[test]
    fn experimental_models_hidden_by_default_and_require_download_confirmation() {
        let mut state = CoachPaneState::default();
        assert!(!state.experimental_models);
        assert!(state
            .visible_models()
            .iter()
            .any(|m| m.id == "ministral-3-3b"));
        assert!(!state
            .visible_models()
            .iter()
            .any(|m| m.id == "codestral-22b"));

        state.experimental_models = true;
        assert!(state
            .visible_models()
            .iter()
            .any(|m| m.id == "codestral-22b"));

        // Standard model starts download directly.
        assert_eq!(
            state.request_model_download("ministral-3-3b"),
            Some(CoachAction::DownloadBuiltinModel(
                "ministral-3-3b".to_string()
            ))
        );
        assert_eq!(state.pending_download_confirm_model_id, None);

        // Experimental non-production model requires explicit confirmation before download.
        assert_eq!(state.request_model_download("codestral-22b"), None);
        assert_eq!(
            state.pending_download_confirm_model_id.as_deref(),
            Some("codestral-22b")
        );
    }

    #[test]
    fn builtin_model_combo_suffix_covers_all_states() {
        assert_eq!(builtin_model_combo_suffix(false, false, true), "");
        assert_eq!(
            builtin_model_combo_suffix(false, false, false),
            " [download]"
        );
        assert_eq!(
            builtin_model_combo_suffix(false, true, true),
            " [experimental]"
        );
        assert_eq!(
            builtin_model_combo_suffix(false, true, false),
            " [experimental, download]"
        );
        assert_eq!(
            builtin_model_combo_suffix(true, false, true),
            " [no longer offered]"
        );
        assert_eq!(
            builtin_model_combo_suffix(true, true, false),
            " [no longer offered]"
        );
    }

    #[test]
    fn retired_models_hidden_until_present_on_disk_and_never_downloadable() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut state = CoachPaneState {
            models_dir: temp.path().to_path_buf(),
            ..CoachPaneState::default()
        };
        state.refresh_downloaded_models();
        assert!(!state
            .visible_models()
            .iter()
            .any(|m| m.id == "qwen2.5-coder-1.5b"));
        assert_eq!(state.request_model_download("qwen2.5-coder-1.5b"), None);

        // Once present on disk, the retired model appears with its "no longer offered" tag.
        let legacy = crate::coach_models::find_builtin_model("qwen2.5-coder-1.5b").expect("legacy");
        std::fs::write(
            crate::coach_models::model_file_path(temp.path(), legacy),
            b"gguf",
        )
        .expect("write");
        state.refresh_downloaded_models();
        let listed = state
            .visible_models()
            .into_iter()
            .find(|m| m.id == "qwen2.5-coder-1.5b")
            .expect("installed retired model should stay visible for removal");
        assert!(listed.retired);
        assert_eq!(listed.note, Some("no longer offered"));
    }

    #[test]
    fn per_sketch_history_tracks_order_switches_and_clears_cleanly() {
        let mut state = CoachPaneState::default();
        state.set_active_sketch("example:dither".to_string());

        state.push_turn(
            CoachMode::Hint,
            "[HINT] How does dithering work?".to_string(),
            "How does dithering work?".to_string(),
            Vec::new(),
        );
        if let Some(t) = state.active_turn_mut() {
            t.raw_response = "<think>\n\n</think>\n\nUses **Floyd-Steinberg**.".to_string();
            t.streaming = false;
            t.sync_derived();
        }
        state.push_turn(
            CoachMode::Hint,
            "[HINT] What about the circle?".to_string(),
            "What about the circle?".to_string(),
            Vec::new(),
        );
        if let Some(t) = state.active_turn_mut() {
            t.raw_response =
                "<think>check circle</think>\nAnimated via `frame_count()`.".to_string();
            t.streaming = false;
            t.sync_derived();
        }

        assert_eq!(state.current_turns().len(), 2);
        assert_eq!(
            state.current_turns()[0].user_label,
            "[HINT] How does dithering work?"
        );
        assert_eq!(
            state.current_turns()[1].user_label,
            "[HINT] What about the circle?"
        );
        assert_eq!(state.current_turns()[0].thoughts, "");
        assert_eq!(state.current_turns()[1].thoughts, "check circle");
        let hist = state.recent_history_for_prompt();
        assert_eq!(hist.len(), 2);
        assert_eq!(hist[0].user, "How does dithering work?");
        assert_eq!(hist[0].assistant, "Uses **Floyd-Steinberg**.");
        assert_eq!(hist[1].assistant, "Animated via `frame_count()`.");

        // Switch to another sketch -> separate history; switch back -> preserved
        state.set_active_sketch("example:gradient".to_string());
        assert!(state.current_turns().is_empty());
        state.push_turn(
            CoachMode::Explain,
            "[EXPLAIN] Explain gradient".to_string(),
            "Explain gradient".to_string(),
            Vec::new(),
        );
        assert_eq!(state.current_turns().len(), 1);

        state.set_active_sketch("example:dither".to_string());
        assert_eq!(state.current_turns().len(), 2);

        // Clear only clears active sketch
        state.clear_current_history();
        assert!(state.current_turns().is_empty());
        state.set_active_sketch("example:gradient".to_string());
        assert_eq!(state.current_turns().len(), 1);
    }

    fn collect_rendered_text(shapes: &[egui::epaint::ClippedShape]) -> String {
        fn visit_shape(shape: &egui::epaint::Shape, out: &mut String) {
            match shape {
                egui::epaint::Shape::Text(ts) => {
                    out.push_str(ts.galley.text());
                    out.push('\n');
                }
                egui::epaint::Shape::Vec(children) => {
                    for ch in children {
                        visit_shape(ch, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = String::new();
        for cs in shapes {
            visit_shape(&cs.shape, &mut out);
        }
        out
    }

    #[test]
    fn headless_egui_renders_coach_thread_markdown_diff_and_strips_think_in_both_themes() {
        use crate::coach::format_code_diff_summary;
        use crate::theme::{apply_theme, install_embedded_font};

        let mut state = CoachPaneState {
            open: true,
            opted_in: true,
            ..CoachPaneState::default()
        };
        state.set_active_sketch("example:dither".to_string());

        // Turn 1: empty think block + rich markdown (headings, bold, italic, code, lists, Rust/WGSL fenced blocks, link)
        state.push_turn(
            CoachMode::Hint,
            "[HINT] How does the dithering work?".to_string(),
            "How does the dithering work?".to_string(),
            Vec::new(),
        );
        if let Some(t) = state.active_turn_mut() {
            t.raw_response = concat!(
                "<think>\n\n</think>\n\n",
                "## Floyd-Steinberg\n\n",
                "Uses **Floyd-Steinberg** and *error diffusion* with `dither(DitherAlgorithm::Floyd, 3)`.\n\n",
                "- Bullet item with [dither docs](https://timrodenbroeker.github.io/hipparchia/reference/dither/)\n\n",
                "1. Step one\n2. Step two\n\n",
                "```rust\nfn draw() { fill(127); }\n```\n\n",
                "```wgsl\nfn shade(uv: vec2f, color: vec4f) -> vec4f { return color; }\n```",
            )
            .to_string();
            t.streaming = false;
            t.sync_derived();
        }

        // Turn 2: non-empty think block (should show collapsed [THOUGHTS], never raw <think>)
        state.push_turn(
            CoachMode::Explain,
            "[EXPLAIN] line 32: E0308: mismatched types".to_string(),
            "[EXPLAIN] line 32: E0308: mismatched types".to_string(),
            Vec::new(),
        );
        if let Some(t) = state.active_turn_mut() {
            t.raw_response =
                "<think>Check circle signature</think>\nPass `f32` values like `30.0`.".to_string();
            t.streaming = false;
            t.sync_derived();
        }

        // Turn 3: verified CODE diff + [APPLY]
        state.push_turn(
            CoachMode::Code,
            "[CODE] Fix line 5".to_string(),
            "Fix line 5".to_string(),
            Vec::new(),
        );
        if let Some(t) = state.active_turn_mut() {
            let orig = "fn draw() {\n    circle(64, 64, 30);\n}\n";
            let fixed = "fn draw() {\n    circle(64.0, 64.0, 30.0);\n}\n";
            t.raw_response =
                "Convert ints to `f32`.\n```rust\ncircle(64.0, 64.0, 30.0);\n```".to_string();
            t.streaming = false;
            t.code_verify = Some(CodeVerifyResult::Verified {
                code: fixed.to_string(),
            });
            t.code_diff = Some(format_code_diff_summary(&t.raw_response, orig, fixed, 1));
            t.sync_derived();
        }

        // Turn 4: streaming open <think> (should hide open think and show Thinking...)
        state.push_turn(
            CoachMode::Hint,
            "[HINT] What about the circle?".to_string(),
            "What about the circle?".to_string(),
            Vec::new(),
        );
        if let Some(t) = state.active_turn_mut() {
            t.raw_response = "<think>secret unclosed reasoning".to_string();
            t.streaming = true;
            t.sync_derived();
        }

        for dark_mode in [true, false] {
            for syntax_enabled in [true, false] {
                let ctx = egui::Context::default();
                install_embedded_font(&ctx);
                let palette = apply_theme(&ctx, dark_mode);

                let raw_input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::pos2(0.0, 0.0),
                        egui::vec2(900.0, 1200.0),
                    )),
                    ..Default::default()
                };
                let mut full_output = ctx.run_ui(raw_input, |ui| {
                    let _ = show_coach_panel(ui, &mut state, false, syntax_enabled, palette);
                });

                let rendered = collect_rendered_text(&full_output.shapes);
                full_output.textures_delta.clear();
                assert!(
                    rendered.contains("[HINT] How does the dithering work?"),
                    "user question must be visible in thread (dark={dark_mode})"
                );
                assert!(
                    rendered.contains("[EXPLAIN] line 32: E0308: mismatched types"),
                    "diagnostic action label must be visible in thread"
                );
                assert!(rendered.contains("Floyd-Steinberg"));
                assert!(rendered.contains("dither(DitherAlgorithm::Floyd, 3)"));
                assert!(
                    rendered.contains("[THOUGHTS]"),
                    "non-empty thoughts should show [THOUGHTS] toggle"
                );
                assert!(
                    !rendered.contains("Check circle signature"),
                    "collapsed thoughts must stay hidden by default"
                );
                assert!(
                    rendered.contains("[CLEAR]"),
                    "[CLEAR] must be visible when thread is non-empty"
                );
                assert!(rendered.contains("[BUILDS OK]") && rendered.contains("[APPLY]"));
                assert!(rendered.contains("Thinking..."));
                assert!(
                    !rendered.contains("<think>") && !rendered.contains("</think>"),
                    "raw think tags must never render in egui output"
                );
                assert!(
                    !rendered.contains("secret unclosed reasoning"),
                    "open streaming think content must stay hidden"
                );
            }
        }
    }

    #[test]
    fn remote_server_confirmation_gating_per_host_memory_and_context_window() {
        use crate::theme::{apply_theme, install_embedded_font};

        let mut state = CoachPaneState {
            open: true,
            opted_in: true,
            engine: CoachEngine::External,
            ..CoachPaneState::default()
        };

        // 1. Loopback connects immediately without any notice
        let local_act = state
            .request_external_connect(
                "http://localhost:11434/v1",
                "qwen2.5-coder:1.5b",
                "",
                "",
                false,
            )
            .expect("valid loopback");
        assert!(matches!(
            local_act,
            Some(CoachAction::SaveExternalConfig { .. })
        ));
        assert!(state.pending_remote_confirm.is_none());
        assert!(state.is_chat_ready());

        // 2. Non-loopback host arms confirmation and blocks chat until confirmed
        let remote_act = state
            .request_external_connect(
                "https://ollama.example.com",
                "qwen4:32b",
                "id1",
                "sec1",
                false,
            )
            .expect("valid remote");
        assert!(
            remote_act.is_none(),
            "must not emit connect action before confirmation"
        );
        let pending = state
            .pending_remote_confirm
            .as_ref()
            .expect("must arm pending remote confirm");
        assert_eq!(pending.host_key, "ollama.example.com");
        assert_eq!(pending.endpoint, "https://ollama.example.com/v1");
        assert!(!state.is_chat_ready());

        // Verify headless egui renders the one-time notice and confirm button without leaking secret
        let ctx = egui::Context::default();
        install_embedded_font(&ctx);
        let palette = apply_theme(&ctx, true);
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(900.0, 800.0),
            )),
            ..Default::default()
        };
        let mut full_output = ctx.run_ui(raw_input, |ui| {
            let _ = show_coach_panel(ui, &mut state, false, true, palette);
        });
        let rendered = collect_rendered_text(&full_output.shapes);
        full_output.textures_delta.clear();
        assert!(rendered.contains("Your sketch code and questions will be sent to ollama.example.com. Only use servers you trust."));
        assert!(rendered.contains("[CONFIRM & CONNECT]"));
        assert!(
            !rendered.contains("sec1"),
            "secret must never be rendered in plain text"
        );

        // 3. Trusting host remembers it and unlocks direct connect + chat readiness
        state
            .trusted_remote_hosts
            .insert("ollama.example.com".to_string());
        state.endpoint = "https://ollama.example.com/v1".to_string();
        state.model = "qwen4:32b".to_string();
        let trusted_act = state
            .request_external_connect("https://ollama.example.com/v1", "qwen4:32b", "", "", false)
            .expect("trusted remote");
        assert!(matches!(
            trusted_act,
            Some(CoachAction::SaveExternalConfig { .. })
        ));
        assert!(state.pending_remote_confirm.is_none());
        assert!(state.is_chat_ready());

        // 4. Context window uses server-reported context if available, else default
        assert_eq!(state.active_context_window(), DEFAULT_COACH_CONTEXT_WINDOW);
        state
            .external_model_contexts
            .insert("qwen4:32b".to_string(), 16_384);
        assert_eq!(state.active_context_window(), 16_384);
        state.model = "unreported-model".to_string();
        assert_eq!(state.active_context_window(), DEFAULT_COACH_CONTEXT_WINDOW);

        // 5. Debug representation of CoachPaneState never leaks CF secret
        state.cf_access_client_secret = "super-secret-value".to_string();
        let dbg = format!("{state:?}");
        assert!(!dbg.contains("super-secret-value"));
    }

    #[test]
    fn opt_in_intro_copy_follows_selected_engine_and_uses_compact_mode_legend() {
        use crate::theme::{apply_theme, install_embedded_font};

        assert_eq!(
            coach_intro_copy(
                CoachEngine::BuiltIn,
                true,
                "https://ollama.example.com/v1",
                CliAgentTool::Claude
            ),
            "Runs on this device. Your code stays here."
        );
        assert_eq!(
            coach_intro_copy(
                CoachEngine::External,
                true,
                "http://localhost:11434/v1",
                CliAgentTool::Claude
            ),
            "Runs on this device. Your code stays here."
        );
        assert_eq!(
            coach_intro_copy(
                CoachEngine::External,
                false,
                "http://127.0.0.1:11434/v1",
                CliAgentTool::Claude
            ),
            "Runs on this device. Your code stays here."
        );
        assert_eq!(
            coach_intro_copy(
                CoachEngine::External,
                true,
                "http://[::1]:11434/v1",
                CliAgentTool::Claude
            ),
            "Runs on this device. Your code stays here."
        );
        assert_eq!(
            coach_intro_copy(
                CoachEngine::External,
                true,
                "https://ollama.example.com/v1",
                CliAgentTool::Claude
            ),
            "Uses ollama.example.com. Your code is sent there."
        );
        assert_eq!(
            coach_intro_copy(
                CoachEngine::External,
                true,
                "http://192.168.1.50:11434/v1",
                CliAgentTool::Claude
            ),
            "Uses 192.168.1.50:11434. Your code is sent there."
        );
        assert_eq!(
            coach_intro_copy(CoachEngine::External, true, "", CliAgentTool::Claude),
            "Uses your server. Your code is sent there."
        );
        assert!(
            coach_intro_copy(CoachEngine::CliAgent, true, "", CliAgentTool::Claude)
                .contains("Anthropic")
        );
        assert!(
            coach_intro_copy(CoachEngine::CliAgent, true, "", CliAgentTool::OpenCode)
                .contains("OpenCode provider")
        );
        assert!(
            coach_intro_copy(CoachEngine::CliAgent, true, "", CliAgentTool::MistralVibe)
                .contains("untested")
        );

        let ctx = egui::Context::default();
        install_embedded_font(&ctx);
        let palette = apply_theme(&ctx, true);

        let mut state = CoachPaneState {
            opt_in_dialog_open: true,
            bundled_llama_path: Some(std::path::PathBuf::from("/fake/llama-server")),
            draft_engine: CoachEngine::BuiltIn,
            draft_endpoint: "http://localhost:11434/v1".to_string(),
            ..CoachPaneState::default()
        };

        let render_dialog = |state: &mut CoachPaneState| -> String {
            let mut text = String::new();
            for _ in 0..2 {
                let raw_input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::pos2(0.0, 0.0),
                        egui::vec2(1000.0, 800.0),
                    )),
                    ..Default::default()
                };
                let mut out = ctx.run_ui(raw_input, |ui| {
                    let _ = show_coach_opt_in_dialog(ui.ctx(), state, palette);
                });
                text = collect_rendered_text(&out.shapes);
                out.textures_delta.clear();
            }
            text
        };

        let builtin_text = render_dialog(&mut state);
        assert!(
            builtin_text.contains("Runs on this device. Your code stays here."),
            "got: {builtin_text}"
        );
        assert!(
            builtin_text.contains("HINT nudges · EXPLAIN explains · CODE fixes"),
            "got: {builtin_text}"
        );
        assert!(!builtin_text.contains("never leaves"));
        assert!(!builtin_text.contains("verified with rustc"));

        state.draft_engine = CoachEngine::External;
        state.draft_endpoint = "https://ollama.example.com/v1".to_string();
        let remote_text = render_dialog(&mut state);
        assert!(
            remote_text.contains("Uses ollama.example.com. Your code is sent there."),
            "got: {remote_text}"
        );
        assert!(
            remote_text.contains("HINT nudges · EXPLAIN explains · CODE fixes"),
            "got: {remote_text}"
        );
        assert!(!remote_text.contains("Runs on this device. Your code stays here."));
    }

    fn find_rendered_text_entry(
        shapes: &[egui::epaint::ClippedShape],
        needle: &str,
    ) -> Option<(egui::Rect, egui::Color32)> {
        fn visit(shape: &egui::epaint::Shape, needle: &str) -> Option<(egui::Rect, egui::Color32)> {
            match shape {
                egui::epaint::Shape::Text(ts) => {
                    if ts.galley.text().contains(needle) {
                        let color = ts
                            .override_text_color
                            .or_else(|| {
                                ts.galley
                                    .job
                                    .sections
                                    .first()
                                    .map(|s| s.format.color)
                                    .filter(|c| *c != egui::Color32::PLACEHOLDER)
                            })
                            .unwrap_or(ts.fallback_color);
                        return Some((ts.galley.rect.translate(ts.pos.to_vec2()), color));
                    }
                    None
                }
                egui::epaint::Shape::Vec(children) => {
                    for ch in children {
                        if let Some(found) = visit(ch, needle) {
                            return Some(found);
                        }
                    }
                    None
                }
                _ => None,
            }
        }
        for cs in shapes {
            if let Some(found) = visit(&cs.shape, needle) {
                return Some(found);
            }
        }
        None
    }

    #[test]
    fn opt_in_primary_action_labels_and_download_fraction_cover_all_states() {
        assert_eq!(
            builtin_opt_in_action_label(false, false),
            "[DOWNLOAD & ENABLE]"
        );
        assert_eq!(
            builtin_opt_in_action_label(false, true),
            "[CONFIRM & DOWNLOAD]"
        );
        assert_eq!(
            builtin_opt_in_action_label(true, false),
            "[ENABLE LOCAL COACH]"
        );
        assert_eq!(
            builtin_opt_in_action_label(true, true),
            "[ENABLE LOCAL COACH]"
        );

        assert_eq!(external_opt_in_action_label(false), "[ENABLE COACH]");
        assert_eq!(external_opt_in_action_label(true), "[CONFIRM & ENABLE]");

        assert_eq!(download_progress_fraction(0, 0), 0.0);
        assert_eq!(download_progress_fraction(500, 0), 0.0);
        assert_eq!(download_progress_fraction(0, 1000), 0.0);
        assert!((download_progress_fraction(250, 1000) - 0.25).abs() < 1e-6);
        assert_eq!(download_progress_fraction(1500, 1000), 1.0);
    }

    #[test]
    fn opt_in_dialog_renders_visible_primary_button_and_non_overlapping_checkbox_in_both_themes() {
        use crate::theme::{apply_theme, install_embedded_font};

        for dark_mode in [true, false] {
            let ctx = egui::Context::default();
            install_embedded_font(&ctx);
            let palette = apply_theme(&ctx, dark_mode);

            let mut state = CoachPaneState {
                opt_in_dialog_open: true,
                bundled_llama_path: Some(PathBuf::from("/fake/llama-server")),
                draft_engine: CoachEngine::BuiltIn,
                ..CoachPaneState::default()
            };

            let render_shapes = |state: &mut CoachPaneState| -> Vec<egui::epaint::ClippedShape> {
                let mut shapes = Vec::new();
                for _ in 0..3 {
                    let raw_input = egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::pos2(0.0, 0.0),
                            egui::vec2(1200.0, 900.0),
                        )),
                        ..Default::default()
                    };
                    let mut out = ctx.run_ui(raw_input, |ui| {
                        let _ = show_coach_opt_in_dialog(ui.ctx(), state, palette);
                    });
                    shapes = out.shapes;
                    out.textures_delta.clear();
                }
                shapes
            };

            // 1. Default built-in state: [DOWNLOAD & ENABLE] must be visible (not palette.bg),
            //    and the Experimental models checkbox must not overlap the heading text.
            let shapes = render_shapes(&mut state);
            let (_, dl_color) = find_rendered_text_entry(&shapes, "[DOWNLOAD & ENABLE]")
                .expect("primary download button must render");
            assert_eq!(
                dl_color, palette.fg,
                "[DOWNLOAD & ENABLE] text must use foreground color, never background (dark={dark_mode})"
            );
            assert_ne!(dl_color, palette.bg);

            let (heading_rect, _) = find_rendered_text_entry(&shapes, "Pick a local model")
                .expect("model picker heading must render");
            let (exp_rect, _) = find_rendered_text_entry(&shapes, "Experimental models")
                .expect("Experimental models checkbox must render");
            assert!(
                !heading_rect.intersects(exp_rect),
                "heading {heading_rect:?} and checkbox {exp_rect:?} must not overlap (dark={dark_mode})"
            );
            assert!(
                exp_rect.min.y >= heading_rect.max.y,
                "checkbox should sit cleanly below the heading line (dark={dark_mode})"
            );

            // 2. Enabling experimental models (including long Codestral 22B description) keeps
            //    the dialog width bounded rather than stretching across the viewport.
            state.experimental_models = true;
            let exp_shapes = render_shapes(&mut state);
            let max_text_width = exp_shapes
                .iter()
                .map(|cs| cs.shape.visual_bounding_rect().width())
                .fold(0.0_f32, f32::max);
            assert!(
                max_text_width < 620.0,
                "opt-in dialog with experimental models should wrap within ~560px, got {max_text_width} (dark={dark_mode})"
            );

            // 3. External engine primary button [ENABLE COACH] must also be high contrast.
            state.draft_engine = CoachEngine::External;
            let ext_shapes = render_shapes(&mut state);
            let (_, ext_color) = find_rendered_text_entry(&ext_shapes, "[ENABLE COACH]")
                .expect("[ENABLE COACH] button must render");
            assert_eq!(ext_color, palette.fg);
            assert_ne!(ext_color, palette.bg);
        }
    }

    #[test]
    fn coach_download_banner_uses_slim_square_progress_bar_and_keeps_percentage() {
        use crate::theme::{apply_theme, install_embedded_font, MONO_PROGRESS_BAR_HEIGHT};

        for dark_mode in [true, false] {
            let ctx = egui::Context::default();
            install_embedded_font(&ctx);
            let palette = apply_theme(&ctx, dark_mode);

            let mut state = CoachPaneState {
                open: true,
                opted_in: true,
                engine: CoachEngine::BuiltIn,
                bundled_llama_path: Some(PathBuf::from("/fake/llama-server")),
                downloading_model_id: Some("gemma-4-e4b".to_string()),
                download_bytes: 602_931_200, // ~575 MB (~12%)
                download_total: 4_977_171_584,
                ..CoachPaneState::default()
            };

            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1200.0, 900.0),
                )),
                ..Default::default()
            };
            let mut out = ctx.run_ui(raw_input, |ui| {
                let _ = show_coach_panel(ui, &mut state, false, true, palette);
            });

            let rendered = collect_rendered_text(&out.shapes);
            assert!(rendered.contains("Downloading Gemma 4 E4B"));
            assert!(rendered.contains("12%"));
            assert!(rendered.contains("[CANCEL DOWNLOAD]"));

            // Every rect inside the Coach panel must have zero rounding (no pill progress bar)
            // and we must see the slim progress bar track (height == MONO_PROGRESS_BAR_HEIGHT).
            let mut saw_slim_track = false;
            let mut saw_slim_fill = false;
            fn inspect_rects(
                shape: &egui::epaint::Shape,
                palette: MonoPalette,
                saw_slim_track: &mut bool,
                saw_slim_fill: &mut bool,
            ) {
                match shape {
                    egui::epaint::Shape::Rect(rs) => {
                        assert_eq!(
                            rs.corner_radius,
                            egui::CornerRadius::ZERO,
                            "Coach panel rects must stay square-cornered, got {:?} for {:?}",
                            rs.corner_radius,
                            rs.rect
                        );
                        if (rs.rect.height() - MONO_PROGRESS_BAR_HEIGHT).abs() < 0.1
                            && rs.rect.width() > 100.0
                            && rs.fill == palette.bg
                        {
                            *saw_slim_track = true;
                        }
                        if rs.rect.height() > 1.0
                            && rs.rect.height() < MONO_PROGRESS_BAR_HEIGHT
                            && rs.fill == palette.fg
                            && rs.rect.width() > 10.0
                        {
                            *saw_slim_fill = true;
                        }
                    }
                    egui::epaint::Shape::Vec(children) => {
                        for ch in children {
                            inspect_rects(ch, palette, saw_slim_track, saw_slim_fill);
                        }
                    }
                    _ => {}
                }
            }
            for cs in &out.shapes {
                inspect_rects(&cs.shape, palette, &mut saw_slim_track, &mut saw_slim_fill);
            }
            out.textures_delta.clear();
            assert!(
                saw_slim_track,
                "expected slim monochrome progress track (dark={dark_mode})"
            );
            assert!(
                saw_slim_fill,
                "expected slim monochrome progress fill (dark={dark_mode})"
            );
        }
    }

    #[test]
    fn coach_panel_width_stays_stable_during_streaming_long_turns_and_cfg_drawer() {
        use crate::coach::{format_code_diff_summary, CodeVerifyResult};
        use crate::theme::{apply_theme, install_embedded_font};

        let assert_stable_width = |label: &str,
                                   ppp: f32,
                                   setup: &dyn Fn(&mut CoachPaneState),
                                   frames: usize| {
            let ctx = egui::Context::default();
            install_embedded_font(&ctx);
            let palette = apply_theme(&ctx, true);

            let mut state = CoachPaneState {
                open: true,
                opted_in: true,
                engine: CoachEngine::BuiltIn,
                bundled_llama_path: Some(PathBuf::from("/fake/llama-server")),
                sidecar_endpoint: Some("http://127.0.0.1:12345/v1".to_string()),
                downloaded_model_ids: ["gemma-4-e4b".to_string()].into_iter().collect(),
                ..CoachPaneState::default()
            };
            setup(&mut state);

            let mut widths = Vec::with_capacity(frames);
            let mut last_shapes = Vec::new();
            for _ in 0..frames {
                let mut raw_input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::pos2(0.0, 0.0),
                        egui::vec2(1440.0, 900.0),
                    )),
                    ..Default::default()
                };
                if let Some(vp) = raw_input.viewports.get_mut(&egui::ViewportId::ROOT) {
                    vp.native_pixels_per_point = Some(ppp);
                }
                let mut panel_w = 0.0;
                let mut out = ctx.run_ui(raw_input, |ui| {
                    let before = ui.available_rect_before_wrap().width();
                    let _ = show_coach_panel(ui, &mut state, false, true, palette);
                    let after = ui.available_rect_before_wrap().width();
                    panel_w = before - after;
                });
                widths.push(panel_w);
                last_shapes = out.shapes;
                out.textures_delta.clear();
            }
            let first = widths[0];
            let last = *widths.last().unwrap();
            assert!(
                (last - first).abs() <= 0.5 && last <= 350.5,
                "Coach panel width drifted for '{label}' (ppp={ppp}): frame0={first}, frame{frames}={last}"
            );
            last_shapes
        };

        for ppp in [1.0_f32, 2.0_f32] {
            assert_stable_width("empty", ppp, &|_| {}, 30);
            assert_stable_width(
                "streaming with [STOP] button",
                ppp,
                &|s| {
                    s.streaming = true;
                },
                40,
            );
            assert_stable_width(
                "long user message with spaces",
                ppp,
                &|s| {
                    s.push_turn(
                        CoachMode::Ask,
                        "[ASK] can you teel me whats going on wiuth this sketch? ".repeat(5),
                        "can you teel me whats going on wiuth this sketch?".into(),
                        vec![],
                    );
                },
                25,
            );
            assert_stable_width(
                "long unbreakable user token",
                ppp,
                &|s| {
                    s.push_turn(
                        CoachMode::Ask,
                        format!("[ASK] {}", "x".repeat(120)),
                        "q".into(),
                        vec![],
                    );
                },
                25,
            );
            let answer_shapes = assert_stable_width(
                "markdown + link + code block + REF",
                ppp,
                &|s| {
                    let docs: Vec<_> = crate::coach_catalogue::COACH_REFERENCE_DOCS
                        .iter()
                        .take(3)
                        .collect();
                    s.push_turn(
                        CoachMode::Ask,
                        "[ASK] can you teel me whats going on wiuth this sketch?".into(),
                        "can you teel me whats going on wiuth this sketch?".into(),
                        docs,
                    );
                    if let Some(t) = s.active_turn_mut() {
                        t.raw_response = concat!(
                        "This sketch draws a monochrome pattern using `fill(255)` and `circle(64.0, 64.0, 30.0)`.\n\n",
                        "- Bullet with `very_long_inline_code_identifier_that_must_wrap_cleanly()`.\n\n",
                        "Reference: [Hipparchia Reference](https://timrodenbroeker.github.io/hipparchia/reference/)\n\n",
                        "```rust\nfn super_long_function_name_exceeding_350_pixels_easily(a: f32, b: f32, c: f32) -> f32 { a + b + c }\n```"
                    ).into();
                        t.streaming = false;
                        t.sync_derived();
                    }
                },
                25,
            );
            // Toolbar [COACH] and [HINT*] must not overlap when [CLEAR] is shown.
            if let (Some((coach_rect, _)), Some((hint_rect, _))) = (
                find_rendered_text_entry(&answer_shapes, "[COACH]"),
                find_rendered_text_entry(&answer_shapes, "[HINT"),
            ) {
                assert!(
                    !coach_rect.intersects(hint_rect),
                    "toolbar [COACH] {coach_rect:?} and [HINT] {hint_rect:?} must not overlap (ppp={ppp})"
                );
            }

            let diff_shapes = assert_stable_width(
                "CODE diff + verified [APPLY]",
                ppp,
                &|s| {
                    s.push_turn(CoachMode::Code, "[CODE] fix".into(), "fix".into(), vec![]);
                    if let Some(t) = s.active_turn_mut() {
                        let orig = "fn draw() {\n    let a_very_long_variable_name = circle(64, 64, 30);\n}\n";
                        let fixed = "fn draw() {\n    let a_very_long_variable_name = circle(64.0, 64.0, 30.0);\n}\n";
                        t.raw_response = "Fixed".into();
                        t.streaming = false;
                        t.code_verify = Some(CodeVerifyResult::Verified { code: fixed.into() });
                        t.code_diff =
                            Some(format_code_diff_summary(&t.raw_response, orig, fixed, 1));
                        t.sync_derived();
                    }
                },
                25,
            );
            let (_, apply_color) = find_rendered_text_entry(&diff_shapes, "[APPLY]")
                .expect("[APPLY] button must render");
            assert_eq!(
                apply_color,
                MonoPalette::for_mode(true).fg,
                "[APPLY] button text must be high-contrast foreground color"
            );

            assert_stable_width(
                "CFG drawer open with experimental + confirm",
                ppp,
                &|s| {
                    s.config_open = true;
                    s.experimental_models = true;
                    s.pending_download_confirm_model_id = Some("codestral-22b".to_string());
                },
                25,
            );
            assert_stable_width(
                "long server error + question_input",
                ppp,
                &|s| {
                    s.server_error = Some(
                    "Connection refused to http://very-long-hostname.internal.example.com:11434/v1/chat/completions"
                        .into(),
                );
                    s.question_input = "a".repeat(200);
                },
                25,
            );
        }
    }

    #[test]
    fn headless_egui_renders_engine_aware_turn_errors_retry_buttons_and_ram_warning() {
        use crate::coach::{format_builtin_sidecar_exit_error, unreachable_server_message};
        use crate::coach_sidecar::SidecarExitReport;
        use crate::theme::{apply_theme, install_embedded_font};

        let ctx = egui::Context::default();
        install_embedded_font(&ctx);
        let palette = apply_theme(&ctx, true);

        let render_panel = |state: &mut CoachPaneState| -> String {
            let mut text = String::new();
            for _ in 0..2 {
                let raw_input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::pos2(0.0, 0.0),
                        egui::vec2(900.0, 1200.0),
                    )),
                    ..Default::default()
                };
                let mut out = ctx.run_ui(raw_input, |ui| {
                    let _ = show_coach_panel(ui, state, false, true, palette);
                });
                text = collect_rendered_text(&out.shapes);
                out.textures_delta.clear();
            }
            text
        };

        // 1. Built-in sidecar start failure explains what [MY OWN SERVER] does.
        let mut state = CoachPaneState {
            open: true,
            opted_in: true,
            bundled_llama_path: Some(PathBuf::from("/fake/llama-server")),
            engine: CoachEngine::BuiltIn,
            sidecar_error: Some("Built-in engine could not start.".to_string()),
            ..CoachPaneState::default()
        };
        let start_fail_text = render_panel(&mut state);
        assert!(start_fail_text.contains("[MY OWN SERVER]"));
        assert!(
            start_fail_text.contains("switches to an external server you run yourself"),
            "got: {start_fail_text}"
        );

        // 2. Built-in crashed per-turn error shows [RETRY ENGINE] and never mentions Ollama.
        state.sidecar_error = None;
        state.sidecar_endpoint = None;
        state.push_turn_with_retry(
            CoachMode::Hint,
            "[HINT] Why does rect fail?".to_string(),
            "Why does rect fail?".to_string(),
            Vec::new(),
            "Why does rect fail?".to_string(),
            None,
        );
        if let Some(t) = state.active_turn_mut() {
            let report = SidecarExitReport {
                status_summary: "signal 9 (SIGKILL)".to_string(),
                stderr_tail: "out of memory".to_string(),
            };
            t.streaming = false;
            t.error = Some(format_builtin_sidecar_exit_error(
                &report,
                Some("connection refused"),
            ));
        }
        let crash_text = render_panel(&mut state);
        assert!(
            crash_text.contains("built-in engine stopped unexpectedly"),
            "got: {crash_text}"
        );
        assert!(crash_text.contains("[RETRY ENGINE]"), "got: {crash_text}");
        assert!(
            !crash_text.to_ascii_lowercase().contains("start ollama"),
            "built-in crash must never say Start Ollama: {crash_text}"
        );

        // 3. Built-in timeout while sidecar is alive shows [RETRY] and no Ollama text.
        state.clear_current_history();
        state.sidecar_endpoint = Some("http://127.0.0.1:41234/v1".to_string());
        state.push_turn_with_retry(
            CoachMode::Ask,
            "Explain shaders".to_string(),
            "Explain shaders".to_string(),
            Vec::new(),
            "Explain shaders".to_string(),
            None,
        );
        if let Some(t) = state.active_turn_mut() {
            t.streaming = false;
            t.error = Some("Stream interrupted: timed out".to_string());
        }
        let timeout_text = render_panel(&mut state);
        assert!(
            timeout_text.contains("took too long"),
            "got: {timeout_text}"
        );
        assert!(timeout_text.contains("[RETRY]"), "got: {timeout_text}");
        assert!(
            !timeout_text.to_ascii_lowercase().contains("ollama"),
            "built-in timeout must never mention Ollama: {timeout_text}"
        );

        // 4. External engine per-turn error keeps local server message and renders [RETRY].
        state.clear_current_history();
        state.engine = CoachEngine::External;
        state.push_turn_with_retry(
            CoachMode::Ask,
            "Help".to_string(),
            "Help".to_string(),
            Vec::new(),
            "Help".to_string(),
            None,
        );
        if let Some(t) = state.active_turn_mut() {
            t.streaming = false;
            t.error = Some(unreachable_server_message(
                "http://localhost:11434/v1",
                "connection refused",
                CoachEngine::External,
            ));
        }
        let ext_text = render_panel(&mut state);
        assert!(
            ext_text.contains("Start Ollama, LM Studio, or llama-server"),
            "got: {ext_text}"
        );
        assert!(ext_text.contains("[RETRY]"), "got: {ext_text}");

        // 5. Opt-in dialog shows RAM warning for oversized model on 8 GB machine without blocking.
        let mut opt_state = CoachPaneState {
            opt_in_dialog_open: true,
            bundled_llama_path: Some(PathBuf::from("/fake/llama-server")),
            draft_engine: CoachEngine::BuiltIn,
            draft_builtin_model_id: "gemma-4-e4b".to_string(),
            detected_system_ram_gb: Some(8),
            ..CoachPaneState::default()
        };
        let mut opt_text = String::new();
        for _ in 0..2 {
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1000.0, 800.0),
                )),
                ..Default::default()
            };
            let mut out = ctx.run_ui(raw_input, |ui| {
                let _ = show_coach_opt_in_dialog(ui.ctx(), &mut opt_state, palette);
            });
            opt_text = collect_rendered_text(&out.shapes);
            out.textures_delta.clear();
        }
        assert!(
            opt_text.contains("recommends >=12 GB RAM") && opt_text.contains("~8 GB"),
            "got: {opt_text}"
        );
        assert!(
            opt_text.contains("[DOWNLOAD & ENABLE]"),
            "user must not be blocked from choosing a larger model: {opt_text}"
        );
    }

    #[test]
    fn coach_model_dropdowns_render_readable_selected_and_hovered_rows_in_both_themes() {
        use crate::theme::{
            apply_theme, find_row_fill_and_text_color, install_embedded_font, wcag_contrast_ratio,
        };

        let verify_dropdown = |dark_mode: bool,
                               engine: CoachEngine,
                               selected_label: &str,
                               unselected_label: &str,
                               expected_rows: &[&str]| {
            let ctx = egui::Context::default();
            install_embedded_font(&ctx);
            let palette = apply_theme(&ctx, dark_mode);
            let expected_sel_fill = ctx.global_style().visuals.selection.bg_fill;

            let mut state = match engine {
                CoachEngine::BuiltIn => CoachPaneState {
                    open: true,
                    opted_in: true,
                    engine: CoachEngine::BuiltIn,
                    bundled_llama_path: Some(PathBuf::from("/fake/llama-server")),
                    builtin_model_id: "qwen3.5-4b".to_string(),
                    downloaded_model_ids: ["gemma-4-e4b".to_string(), "qwen3.5-4b".to_string()]
                        .into_iter()
                        .collect(),
                    ..CoachPaneState::default()
                },
                CoachEngine::External => CoachPaneState {
                    open: true,
                    opted_in: true,
                    engine: CoachEngine::External,
                    model: "qwen3.5:4b".to_string(),
                    available_models: vec![
                        "gemma4:e4b".to_string(),
                        "qwen3.5:4b".to_string(),
                        "ministral-3:3b".to_string(),
                    ],
                    ..CoachPaneState::default()
                },
                CoachEngine::CliAgent => CoachPaneState {
                    open: true,
                    opted_in: true,
                    cli_cloud_opted_in: true,
                    engine: CoachEngine::CliAgent,
                    cli_tool: CliAgentTool::Claude,
                    cli_model: "sonnet".to_string(),
                    ..CoachPaneState::default()
                },
            };

            let make_input = |events: Vec<egui::Event>| egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1200.0, 900.0),
                )),
                events,
                // Simulate opposite OS theme to ensure dropdown popup stays themed
                system_theme: Some(if dark_mode {
                    egui::Theme::Light
                } else {
                    egui::Theme::Dark
                }),
                ..Default::default()
            };

            // Frame 1: locate the collapsed ComboBox button
            let mut out = ctx.run_ui(make_input(vec![]), |ui| {
                let _ = show_coach_panel(ui, &mut state, false, true, palette);
            });
            let (combo_rect, _) = find_rendered_text_entry(&out.shapes, selected_label)
                .unwrap_or_else(|| panic!("collapsed ComboBox '{selected_label}' must render"));
            out.textures_delta.clear();

            // Click the ComboBox button to open its popup
            let click_pos = combo_rect.center();
            for pressed in [true, false] {
                let mut out = ctx.run_ui(
                    make_input(vec![
                        egui::Event::PointerMoved(click_pos),
                        egui::Event::PointerButton {
                            pos: click_pos,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        },
                    ]),
                    |ui| {
                        let _ = show_coach_panel(ui, &mut state, false, true, palette);
                    },
                );
                out.textures_delta.clear();
            }

            // Settle popup sizing pass with pointer outside popup (selected + inactive)
            let mut out = ctx.run_ui(
                make_input(vec![egui::Event::PointerMoved(egui::pos2(10.0, 10.0))]),
                |ui| {
                    let _ = show_coach_panel(ui, &mut state, false, true, palette);
                },
            );
            let rendered = collect_rendered_text(&out.shapes);
            for row in expected_rows {
                assert!(
                    rendered.contains(row),
                    "expected popup row '{row}' in {engine:?} dropdown (dark={dark_mode}), got:\n{rendered}"
                );
            }

            let (sel_row_rect, sel_fill, sel_fg) =
                find_row_fill_and_text_color(&out.shapes, selected_label, palette.bg)
                    .expect("selected popup row must render");
            assert_eq!(
                sel_fill, expected_sel_fill,
                "selected row must use theme selection fill in {engine:?} (dark={dark_mode})"
            );
            assert_ne!(sel_fill, palette.bg);
            assert_ne!(sel_fg, sel_fill);
            assert!(
                wcag_contrast_ratio(sel_fg, sel_fill) >= 7.0,
                "selected row contrast too low in {engine:?} (dark={dark_mode}): fg={sel_fg:?} on fill={sel_fill:?}"
            );

            // Also verify tessellated mesh glyph vertices on the topmost popup mesh
            // containing the selected row fill have >=7:1 contrast against the fill.
            let prims = ctx.tessellate(out.shapes, 1.0);
            let row_band = sel_row_rect.expand(4.0);
            let popup_mesh = prims
                .iter()
                .rev()
                .find_map(|cp| match &cp.primitive {
                    egui::epaint::Primitive::Mesh(mesh)
                        if mesh.vertices.iter().any(|v| {
                            row_band.y_range().contains(v.pos.y)
                                && v.uv == egui::pos2(0.0, 0.0)
                                && v.color == sel_fill
                        }) =>
                    {
                        Some(mesh)
                    }
                    _ => None,
                })
                .expect("expected popup mesh with selected row fill");
            let mut saw_tessellated_glyphs = false;
            for v in &popup_mesh.vertices {
                if row_band.contains(v.pos) && v.uv != egui::pos2(0.0, 0.0) {
                    saw_tessellated_glyphs = true;
                    assert_ne!(
                        v.color, sel_fill,
                        "tessellated selected-row glyph color must differ from row fill"
                    );
                    assert!(
                        wcag_contrast_ratio(v.color, sel_fill) >= 7.0,
                        "tessellated selected-row glyph contrast too low: {:?} on {:?}",
                        v.color,
                        sel_fill
                    );
                }
            }
            assert!(
                saw_tessellated_glyphs,
                "expected tessellated glyphs in selected row of {engine:?} (dark={dark_mode})"
            );
            out.textures_delta.clear();

            // Hover the selected row (2 frames so previous-frame hover state takes effect)
            for _ in 0..2 {
                let mut out = ctx.run_ui(
                    make_input(vec![egui::Event::PointerMoved(sel_row_rect.center())]),
                    |ui| {
                        let _ = show_coach_panel(ui, &mut state, false, true, palette);
                    },
                );
                let (_, fill, fg) =
                    find_row_fill_and_text_color(&out.shapes, selected_label, palette.bg)
                        .expect("hovered selected row must render");
                assert_eq!(fill, expected_sel_fill);
                assert!(
                    wcag_contrast_ratio(fg, fill) >= 7.0,
                    "hovered selected row contrast too low in {engine:?} (dark={dark_mode}): fg={fg:?} on fill={fill:?}"
                );
                out.textures_delta.clear();
            }

            // Locate and hover an unselected row
            let mut out = ctx.run_ui(
                make_input(vec![egui::Event::PointerMoved(egui::pos2(10.0, 10.0))]),
                |ui| {
                    let _ = show_coach_panel(ui, &mut state, false, true, palette);
                },
            );
            let (unsel_row_rect, _, _) =
                find_row_fill_and_text_color(&out.shapes, unselected_label, palette.bg)
                    .expect("unselected popup row must render");
            out.textures_delta.clear();

            for _ in 0..2 {
                let mut out = ctx.run_ui(
                    make_input(vec![egui::Event::PointerMoved(unsel_row_rect.center())]),
                    |ui| {
                        let _ = show_coach_panel(ui, &mut state, false, true, palette);
                    },
                );
                let (_, fill, fg) =
                    find_row_fill_and_text_color(&out.shapes, unselected_label, palette.bg)
                        .expect("hovered unselected row must render");
                assert_eq!(
                    fill, palette.surface,
                    "hovered unselected row should paint surface fill in {engine:?} (dark={dark_mode})"
                );
                assert!(
                    wcag_contrast_ratio(fg, fill) >= 7.0,
                    "hovered unselected row contrast too low in {engine:?} (dark={dark_mode}): fg={fg:?} on fill={fill:?}"
                );
                out.textures_delta.clear();
            }
        };

        for dark_mode in [true, false] {
            verify_dropdown(
                dark_mode,
                CoachEngine::BuiltIn,
                "Qwen3.5 4B",
                "Gemma 4 E2B [download]",
                &[
                    "Gemma 4 E4B",
                    "Gemma 4 E2B [download]",
                    "Qwen3.5 4B",
                    "Qwen3 4B [download]",
                    "Ministral 3 3B [download]",
                ],
            );
            verify_dropdown(
                dark_mode,
                CoachEngine::External,
                "qwen3.5:4b",
                "gemma4:e4b",
                &["gemma4:e4b", "qwen3.5:4b", "ministral-3:3b"],
            );
        }
    }
}
