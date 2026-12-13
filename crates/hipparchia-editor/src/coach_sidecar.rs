//! Bundled `llama-server` discovery and background sidecar process manager.
//!
//! Starts `llama-server` strictly on a free `127.0.0.1` loopback port when the
//! built-in Coach engine is active, waits for `/health`, falls back to CPU if
//! GPU initialization fails, and ensures no orphan process is left behind on
//! Coach close, model switch, editor exit, or panic.

use crate::process_guard::{install_panic_cleanup_hook, kill_all_active_children, ManagedChild};
use crate::toolchain::{bundled_resource_dirs, bundled_resource_dirs_from_exe, new_hidden_command};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

/// Optional environment variable pointing to a `llama-server` binary (or a
/// directory containing `llama-server[.exe]`) for local development and tests.
pub const LLAMA_SERVER_ENV: &str = "HIPPARCHIA_LLAMA_SERVER";

/// Default context window passed to `llama-server` (`-c`).
/// Paired with `-np 1 --reasoning off`, 8192 tokens uses roughly the same KV-cache
/// memory as the old `-c 4096` default (which allocated 4 slots) while fitting the
/// full API card, reference docs, sketch, history, and reply without truncation.
pub const DEFAULT_CONTEXT_SIZE: u32 = 8192;

/// Default maximum wait for `/health` to start responding on a fresh sidecar launch.
pub const DEFAULT_HEALTH_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum total wait for `/health` when `llama-server` is alive and actively reporting
/// HTTP 503 ("Loading model").
pub const DEFAULT_HEALTH_LOADING_CEILING: Duration = Duration::from_secs(300);

const MAX_STDERR_LINES: usize = 40;

fn llama_server_exe_name() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

/// Discovers the bundled `llama-server` binary relative to the running editor executable
/// (or via `HIPPARCHIA_LLAMA_SERVER` if set).
pub fn discover_llama_server() -> Option<PathBuf> {
    if let Some(env_val) = std::env::var_os(LLAMA_SERVER_ENV) {
        let p = PathBuf::from(env_val);
        if p.is_file() {
            return Some(p);
        }
        let in_dir = p.join(llama_server_exe_name());
        if in_dir.is_file() {
            return Some(in_dir);
        }
    }

    let roots = bundled_resource_dirs();
    find_llama_server_in_roots(&roots)
}

/// Discovers a bundled `llama-server` relative to an explicit executable path
/// (without reading environment variables).
pub fn discover_llama_server_from_exe(exe: &Path) -> Option<PathBuf> {
    let roots = bundled_resource_dirs_from_exe(exe);
    find_llama_server_in_roots(&roots)
}

fn find_llama_server_in_roots(roots: &[PathBuf]) -> Option<PathBuf> {
    let bin_name = llama_server_exe_name();
    for root in roots {
        let nested = root.join("llama").join(bin_name);
        if nested.is_file() {
            return Some(nested);
        }
        let direct = root.join(bin_name);
        if direct.is_file() {
            return Some(direct);
        }
    }
    None
}

/// Returns whether this platform should try GPU offload first before falling back to CPU.
pub const fn platform_prefers_gpu() -> bool {
    // macOS arm64 bundles Metal; Windows & Linux bundle Vulkan (which also carries CPU backends).
    // macOS x86_64 bundles CPU/Accelerate only (no Metal dylib).
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
        || cfg!(target_os = "windows")
        || cfg!(target_os = "linux")
}

/// Parses the output of `llama-server --list-devices` (b13146 format, e.g.
/// `  CUDA0: NVIDIA GeForce RTX 5090 (32579 MiB, 30991 MiB free)` or
/// `  MTL0: Apple M4 Pro (16384 MiB, 16384 MiB free)`) and returns the largest
/// non-CPU GPU device's total memory in MiB. Returns `None` if parsing fails
/// or no GPU device is listed.
pub fn parse_llama_list_devices_max_vram_mib(output: &str) -> Option<u64> {
    let mut max_mib: Option<u64> = None;
    for line in output.lines() {
        let trimmed = line.trim();
        let Some((dev_tag, rest)) = trimmed.split_once(':') else {
            continue;
        };
        let tag = dev_tag.trim();
        if tag.is_empty()
            || tag.chars().any(char::is_whitespace)
            || tag.to_ascii_uppercase().starts_with("CPU")
        {
            continue;
        }
        let Some(open_paren) = rest.rfind('(') else {
            continue;
        };
        let Some(close_rel) = rest[open_paren + 1..].find(')') else {
            continue;
        };
        let inside = &rest[open_paren + 1..open_paren + 1 + close_rel];
        let total_part = inside.split(',').next().unwrap_or("").trim();
        let mut parts = total_part.split_whitespace();
        let Some(num_str) = parts.next() else {
            continue;
        };
        let Some(unit) = parts.next() else {
            continue;
        };
        let mib = match unit.to_ascii_lowercase().as_str() {
            "mib" | "mb" => num_str.parse::<u64>().ok(),
            "gib" | "gb" => num_str
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(|v| (v * 1024.0).round() as u64),
            _ => None,
        };
        if let Some(val) = mib.filter(|&v| v > 0) {
            max_mib = Some(max_mib.map_or(val, |prev| prev.max(val)));
        }
    }
    max_mib
}

/// Timeout for short one-shot `llama-server` probe commands (`--version`, `--list-devices`).
const LLAMA_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Result of probing `llama-server --list-devices` for usable GPU backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlamaDeviceProbe {
    /// At least one non-CPU GPU device was reported (with largest VRAM in MiB when parseable).
    HasGpu { max_vram_mib: Option<u64> },
    /// `--list-devices` succeeded and reported no usable GPU devices (CPU-only).
    NoGpu,
    /// `--list-devices` failed, timed out, or produced unrecognizable output.
    Unknown,
}

fn line_is_non_cpu_device(line: &str) -> bool {
    let trimmed = line.trim();
    let Some((dev_tag, rest)) = trimmed.split_once(':') else {
        return false;
    };
    let tag = dev_tag.trim();
    !tag.is_empty()
        && !tag.chars().any(char::is_whitespace)
        && !tag.eq_ignore_ascii_case("available")
        && !tag.to_ascii_uppercase().starts_with("CPU")
        && !rest.trim().is_empty()
}

/// Classifies the combined stdout/stderr of `llama-server --list-devices`.
pub fn parse_llama_list_devices_probe(output: &str, exit_success: bool) -> LlamaDeviceProbe {
    if !exit_success {
        return LlamaDeviceProbe::Unknown;
    }
    if let Some(vram) = parse_llama_list_devices_max_vram_mib(output) {
        return LlamaDeviceProbe::HasGpu {
            max_vram_mib: Some(vram),
        };
    }
    let mut saw_header = false;
    for line in output.lines() {
        let lower = line.trim().to_ascii_lowercase();
        if lower.starts_with("available devices:") {
            saw_header = true;
            continue;
        }
        if saw_header && line_is_non_cpu_device(line) {
            return LlamaDeviceProbe::HasGpu { max_vram_mib: None };
        }
    }
    if saw_header {
        LlamaDeviceProbe::NoGpu
    } else {
        LlamaDeviceProbe::Unknown
    }
}

/// Returns `true` when `llama-server` stderr shows that GPU offload was ignored and
/// inference is actually running on CPU.
pub fn stderr_indicates_cpu_only(stderr: &str) -> bool {
    let lower = stderr.to_ascii_lowercase();
    lower.contains("no usable gpu found")
        || lower.contains("--gpu-layers option will be ignored")
        || lower.contains("no vulkan devices found")
        || lower.contains("found 0 vulkan devices")
}

/// Result of probing whether the bundled `llama-server` binary can execute on this host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlamaProbeResult {
    /// `llama-server --version` exited with status 0.
    Ready { version_output: String },
    /// `llama-server --version` failed to launch, exited non-zero, or timed out.
    Unavailable {
        /// Short user-facing explanation naming the missing library/ABI and suggested fix.
        user_message: String,
        /// Raw exit status and captured stderr/stdout for diagnostics.
        detail: String,
    },
}

impl LlamaProbeResult {
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready { .. })
    }

    pub fn unavailable_message(&self) -> Option<&str> {
        match self {
            Self::Ready { .. } => None,
            Self::Unavailable { user_message, .. } => Some(user_message.as_str()),
        }
    }
}

fn run_llama_subcommand(
    llama_binary: &Path,
    arg: &str,
    timeout: Duration,
) -> Result<Output, String> {
    let mut cmd = new_hidden_command(llama_binary);
    cmd.arg(arg)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to launch {}: {e}", llama_binary.display()))?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "Timed out waiting for `llama-server {arg}` after {}s",
                        timeout.as_secs()
                    ));
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("Failed polling `llama-server {arg}`: {e}"));
            }
        }
    }
    child
        .wait_with_output()
        .map_err(|e| format!("Failed reading output from `llama-server {arg}`: {e}"))
}

fn combine_output(output: &Output) -> String {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    match (stdout.trim().is_empty(), stderr.trim().is_empty()) {
        (true, true) => String::new(),
        (false, true) => stdout.trim().to_string(),
        (true, false) => stderr.trim().to_string(),
        (false, false) => format!("{}\n{}", stdout.trim(), stderr.trim()),
    }
}

/// Diagnoses a failed `llama-server --version` probe into a concise, actionable
/// message naming any missing shared library or GLIBC/GLIBCXX version requirement.
pub fn diagnose_llama_probe_failure(exit_code: Option<i32>, output: &str) -> String {
    // 1. Missing shared library reported by the dynamic linker (ld.so / dyld).
    for line in output.lines() {
        let lower = line.to_ascii_lowercase();
        if lower.contains("error while loading shared libraries:")
            || lower.contains("cannot open shared object file")
            || lower.contains("library not loaded:")
        {
            let lib = extract_missing_library_name(line)
                .unwrap_or_else(|| "a required shared library".to_string());
            let lib_lower = lib.to_ascii_lowercase();
            let fix = if lib_lower.contains("libgomp") {
                "Install libgomp1 (for example: sudo apt install libgomp1), or choose My own server."
                    .to_string()
            } else if lib_lower.contains("libssl") || lib_lower.contains("libcrypto") {
                "Install libssl3 (for example: sudo apt install libssl3), or choose My own server."
                    .to_string()
            } else if lib_lower.contains("libstdc++") {
                "Install libstdc++6 (for example: sudo apt install libstdc++6), or choose My own server."
                    .to_string()
            } else {
                format!("Install the system package providing {lib}, or choose My own server.")
            };
            return format!("Built-in engine cannot run on this system: missing {lib}. {fix}");
        }
    }

    // 2. Symbol version mismatch (e.g. GLIBC_2.34 or GLIBCXX_3.4.30 not found on older distros).
    let missing_versions = extract_missing_symbol_versions(output);
    if !missing_versions.is_empty() {
        return format!(
            "Built-in engine cannot run on this system: {} not found. Use a Linux distribution with glibc 2.34 or newer (such as Debian 12+ or Ubuntu 22.04+), or choose My own server.",
            missing_versions.join(", ")
        );
    }

    // 3. Generic launch/exit failure.
    let code_str = exit_code
        .map(|c| format!("exit code {c}"))
        .unwrap_or_else(|| "terminated by signal".to_string());
    let first_line = output.lines().map(str::trim).find(|l| !l.is_empty());
    match first_line {
        Some(line) => format!(
            "Built-in engine could not start ({code_str}: {line}). Choose My own server or check your system libraries."
        ),
        None => format!(
            "Built-in engine could not start ({code_str}). Choose My own server or check your system libraries."
        ),
    }
}

fn extract_missing_library_name(line: &str) -> Option<String> {
    for marker in [
        "error while loading shared libraries:",
        "Library not loaded:",
        "library not loaded:",
    ] {
        if let Some(idx) = line.find(marker) {
            let rest = line[idx + marker.len()..].trim();
            let candidate = rest.split(':').next().unwrap_or("").trim();
            if !candidate.is_empty() {
                return Some(candidate.to_string());
            }
        }
    }
    for token in line.split_whitespace() {
        let cleaned = token.trim_matches(|c: char| matches!(c, ':' | '\'' | '"' | ',' | '(' | ')'));
        if cleaned.contains(".so") || cleaned.ends_with(".dylib") || cleaned.ends_with(".dll") {
            return Some(cleaned.to_string());
        }
    }
    None
}

fn extract_missing_symbol_versions(output: &str) -> Vec<String> {
    let mut found = Vec::new();
    for line in output.lines() {
        let lower = line.to_ascii_lowercase();
        if !lower.contains("not found") {
            continue;
        }
        for raw_token in line.split(|c: char| {
            c.is_whitespace() || matches!(c, '`' | '\'' | '"' | '(' | ')' | ':' | ',' | ';')
        }) {
            let is_ver = raw_token.starts_with("GLIBC_")
                || raw_token.starts_with("GLIBCXX_")
                || raw_token.starts_with("CXXABI_")
                || raw_token.starts_with("OPENSSL_")
                || raw_token.starts_with("GOMP_");
            if is_ver && !found.iter().any(|v| v == raw_token) {
                found.push(raw_token.to_string());
            }
        }
    }
    found
}

/// Runs `llama-server --version` with a short timeout to verify that the bundled
/// engine binary can execute on this host before offering or downloading a model.
pub fn probe_llama_server(llama_binary: &Path) -> LlamaProbeResult {
    match run_llama_subcommand(llama_binary, "--version", LLAMA_PROBE_TIMEOUT) {
        Ok(output) => {
            let combined = combine_output(&output);
            if output.status.success() {
                LlamaProbeResult::Ready {
                    version_output: combined,
                }
            } else {
                let user_message = diagnose_llama_probe_failure(output.status.code(), &combined);
                let detail = if combined.is_empty() {
                    format!("status={}", output.status)
                } else {
                    format!("status={} | {combined}", output.status)
                };
                LlamaProbeResult::Unavailable {
                    user_message,
                    detail,
                }
            }
        }
        Err(err) => LlamaProbeResult::Unavailable {
            user_message: format!(
                "Built-in engine cannot run on this system ({err}). Choose My own server."
            ),
            detail: err,
        },
    }
}

/// Session-cached wrapper around [`probe_llama_server`] so `llama-server --version`
/// runs at most once per binary path during an editor session.
pub fn probe_llama_server_cached(llama_binary: &Path) -> LlamaProbeResult {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, LlamaProbeResult>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(existing) = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(llama_binary)
        .cloned()
    {
        return existing;
    }
    let result = probe_llama_server(llama_binary);
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(llama_binary.to_path_buf(), result.clone());
    result
}

/// Discovers the bundled `llama-server` via [`discover_llama_server`] and returns
/// its session-cached startup probe result (or `None` if no binary is bundled).
pub fn probe_bundled_llama_server_cached() -> Option<(PathBuf, LlamaProbeResult)> {
    let path = discover_llama_server()?;
    let result = probe_llama_server_cached(&path);
    Some((path, result))
}

/// Runs `llama-server --list-devices` with a short timeout and returns the
/// combined stdout/stderr text.
pub fn run_llama_list_devices(llama_binary: &Path) -> Result<String, String> {
    let output = run_llama_subcommand(llama_binary, "--list-devices", LLAMA_PROBE_TIMEOUT)?;
    let combined = combine_output(&output);
    if output.status.success() {
        Ok(combined)
    } else {
        Err(format!("status={} | {combined}", output.status))
    }
}

/// Runs `llama-server --list-devices` to determine whether any usable GPU device exists.
pub fn probe_llama_gpu_devices(llama_binary: &Path) -> LlamaDeviceProbe {
    let Ok(output) = run_llama_subcommand(llama_binary, "--list-devices", LLAMA_PROBE_TIMEOUT)
    else {
        return LlamaDeviceProbe::Unknown;
    };
    let combined = combine_output(&output);
    parse_llama_list_devices_probe(&combined, output.status.success())
}

/// Runs the bundled `llama-server --list-devices` and returns the largest GPU
/// device's total memory in MiB (or `None` if execution/parsing fails or times out).
pub fn detect_llama_max_gpu_vram_mib(llama_binary: &Path) -> Option<u64> {
    match probe_llama_gpu_devices(llama_binary) {
        LlamaDeviceProbe::HasGpu { max_vram_mib } => max_vram_mib,
        LlamaDeviceProbe::NoGpu | LlamaDeviceProbe::Unknown => None,
    }
}

/// Configuration for starting a managed `llama-server` sidecar.
#[derive(Debug, Clone)]
pub struct SidecarStartConfig {
    pub binary_path: PathBuf,
    pub model_path: PathBuf,
    pub model_alias: String,
    pub context_size: u32,
    pub try_gpu_first: bool,
    /// Optional explicit `-ngl` GPU layer count when GPU offload is active
    /// (`None` uses 99; lower values reduce GPU/Metal contention with animating sketches).
    pub gpu_layers: Option<u32>,
    pub health_timeout: Duration,
    /// Upper bound for waiting while `/health` reports HTTP 503 ("Loading model").
    pub health_loading_ceiling: Duration,
}

impl SidecarStartConfig {
    pub fn new(binary_path: PathBuf, model_path: PathBuf, model_alias: String) -> Self {
        Self {
            binary_path,
            model_path,
            model_alias,
            context_size: DEFAULT_CONTEXT_SIZE,
            try_gpu_first: platform_prefers_gpu(),
            gpu_layers: None,
            health_timeout: DEFAULT_HEALTH_TIMEOUT,
            health_loading_ceiling: DEFAULT_HEALTH_LOADING_CEILING,
        }
    }
}

/// Outcome of successfully starting the built-in `llama-server`.
#[derive(Debug)]
pub struct SidecarStartOutcome {
    pub sidecar: LlamaSidecar,
    pub used_gpu: bool,
    pub gpu_fallback_note: Option<String>,
}

/// Diagnostic snapshot captured when a running sidecar exits unexpectedly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarExitReport {
    pub status_summary: String,
    pub stderr_tail: String,
}

/// Formats an [`ExitStatus`] including Unix signal names (e.g. `signal 9 (SIGKILL)`).
pub fn format_exit_status(status: ExitStatus) -> String {
    if let Some(code) = status.code() {
        return format!("exit code {code}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            let name = match sig {
                libc::SIGKILL => Some("SIGKILL"),
                libc::SIGSEGV => Some("SIGSEGV"),
                libc::SIGABRT => Some("SIGABRT"),
                libc::SIGBUS => Some("SIGBUS"),
                libc::SIGTERM => Some("SIGTERM"),
                libc::SIGILL => Some("SIGILL"),
                libc::SIGFPE => Some("SIGFPE"),
                _ => None,
            };
            return match name {
                Some(n) => format!("signal {sig} ({n})"),
                None => format!("signal {sig}"),
            };
        }
    }
    status.to_string()
}

/// Active child `llama-server` process bound to `127.0.0.1:<port>`.
///
/// Automatically stops the child process on [`Drop`].
#[derive(Debug)]
pub struct LlamaSidecar {
    process: ManagedChild,
    port: u16,
    context_size: u32,
    model_alias: String,
    used_gpu: bool,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}

impl LlamaSidecar {
    /// OpenAI-compatible base URL for this running sidecar (`http://127.0.0.1:<port>/v1`).
    pub fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}/v1", self.port)
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn context_size(&self) -> u32 {
        self.context_size
    }

    pub fn pid(&self) -> u32 {
        self.process.id()
    }

    pub fn model_alias(&self) -> &str {
        &self.model_alias
    }

    pub fn used_gpu(&self) -> bool {
        self.used_gpu
    }

    /// Returns whether the child process is still running.
    pub fn is_running(&mut self) -> bool {
        self.process.is_running()
    }

    /// Checks whether the sidecar process has exited unexpectedly.
    /// Returns `Some(SidecarExitReport)` if it is no longer running, or `None` if still alive.
    pub fn check_unexpected_exit(&mut self) -> Option<SidecarExitReport> {
        if let Some(status) = self.process.last_exit_status() {
            return Some(SidecarExitReport {
                status_summary: format_exit_status(status),
                stderr_tail: self.recent_stderr(),
            });
        }
        match self.process.try_wait() {
            Ok(None) => None,
            Ok(Some(status)) => {
                // Brief pause so the stderr reader thread can flush any final lines.
                thread::sleep(Duration::from_millis(40));
                Some(SidecarExitReport {
                    status_summary: format_exit_status(status),
                    stderr_tail: self.recent_stderr(),
                })
            }
            Err(e) => Some(SidecarExitReport {
                status_summary: format!("status check failed: {e}"),
                stderr_tail: self.recent_stderr(),
            }),
        }
    }

    /// Like [`Self::check_unexpected_exit`], but waits up to `grace` for an in-flight exit
    /// (e.g. right after a socket reset when the child process is still being reaped).
    pub fn check_unexpected_exit_with_grace(
        &mut self,
        grace: Duration,
    ) -> Option<SidecarExitReport> {
        if let Some(report) = self.check_unexpected_exit() {
            return Some(report);
        }
        if grace.is_zero() {
            return None;
        }
        let deadline = Instant::now() + grace;
        while Instant::now() < deadline {
            thread::sleep(Duration::from_millis(15));
            if let Some(report) = self.check_unexpected_exit() {
                return Some(report);
            }
        }
        None
    }

    /// Returns the most recent stderr lines captured from `llama-server`.
    pub fn recent_stderr(&self) -> String {
        let guard = self.stderr_tail.lock().unwrap_or_else(|e| e.into_inner());
        guard.iter().cloned().collect::<Vec<_>>().join("\n")
    }

    /// Terminates the sidecar process cleanly and waits for exit so no orphan remains.
    pub fn stop(&mut self) {
        self.process.stop();
    }
}

impl Drop for LlamaSidecar {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Starts `llama-server` with GPU offload when preferred, automatically falling back
/// to CPU (`-ngl 0 --device none`) if GPU startup fails.
pub fn start_sidecar(
    config: &SidecarStartConfig,
    cancel_flag: &AtomicBool,
) -> Result<SidecarStartOutcome, String> {
    install_panic_cleanup_hook();

    if !config.binary_path.is_file() {
        return Err(format!(
            "Bundled llama-server not found at {}",
            config.binary_path.display()
        ));
    }
    if !config.model_path.is_file() {
        return Err(format!(
            "Model file not found at {}",
            config.model_path.display()
        ));
    }

    let wants_gpu = config.try_gpu_first && config.gpu_layers != Some(0);
    let try_gpu =
        wants_gpu && probe_llama_gpu_devices(&config.binary_path) != LlamaDeviceProbe::NoGpu;

    if try_gpu {
        match spawn_and_wait_health(config, true, cancel_flag) {
            Ok(sidecar) => {
                let used_gpu = sidecar.used_gpu();
                return Ok(SidecarStartOutcome {
                    sidecar,
                    used_gpu,
                    gpu_fallback_note: None,
                });
            }
            Err(gpu_err) => {
                if cancel_flag.load(Ordering::Relaxed) {
                    return Err("Startup cancelled.".to_string());
                }
                match spawn_and_wait_health(config, false, cancel_flag) {
                    Ok(sidecar) => {
                        return Ok(SidecarStartOutcome {
                            sidecar,
                            used_gpu: false,
                            gpu_fallback_note: Some(format!(
                                "GPU startup failed; running on CPU instead ({gpu_err})"
                            )),
                        });
                    }
                    Err(cpu_err) => {
                        return Err(format!(
                            "Built-in engine could not start.\nGPU attempt: {gpu_err}\nCPU fallback: {cpu_err}"
                        ));
                    }
                }
            }
        }
    }

    let sidecar = spawn_and_wait_health(config, false, cancel_flag)?;
    Ok(SidecarStartOutcome {
        sidecar,
        used_gpu: false,
        gpu_fallback_note: None,
    })
}

pub(crate) fn build_sidecar_args(
    config: &SidecarStartConfig,
    port: u16,
    use_gpu: bool,
) -> Vec<std::ffi::OsString> {
    use std::ffi::OsString;
    let mut args: Vec<OsString> = vec![
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string().into(),
        "-m".into(),
        config.model_path.as_os_str().to_os_string(),
        "-a".into(),
        config.model_alias.clone().into(),
        "-c".into(),
        config.context_size.to_string().into(),
        "-np".into(),
        "1".into(),
        "--reasoning".into(),
        "off".into(),
        "--no-webui".into(),
    ];

    let ngl = config.gpu_layers.unwrap_or(99);
    if use_gpu && ngl > 0 {
        args.push("-ngl".into());
        args.push(ngl.to_string().into());
    } else {
        args.push("-ngl".into());
        args.push("0".into());
        args.push("--device".into());
        args.push("none".into());
    }

    args
}

fn spawn_and_wait_health(
    config: &SidecarStartConfig,
    use_gpu: bool,
    cancel_flag: &AtomicBool,
) -> Result<LlamaSidecar, String> {
    if cancel_flag.load(Ordering::Relaxed) {
        return Err("Startup cancelled.".to_string());
    }

    let port = pick_free_loopback_port()?;
    let mut cmd = new_hidden_command(&config.binary_path);
    if let Some(bin_dir) = config.binary_path.parent() {
        cmd.current_dir(bin_dir);
    }

    cmd.args(build_sidecar_args(config, port, use_gpu));

    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut process = ManagedChild::spawn(&mut cmd)
        .map_err(|e| format!("Failed to launch {}: {e}", config.binary_path.display()))?;

    let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(MAX_STDERR_LINES)));
    let saw_cpu_only_stderr = Arc::new(AtomicBool::new(false));
    if let Some(stderr) = process.take_stderr() {
        let tail_clone = Arc::clone(&stderr_tail);
        let cpu_only_clone = Arc::clone(&saw_cpu_only_stderr);
        let _ = thread::Builder::new()
            .name("hipparchia-llama-stderr".into())
            .spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if stderr_indicates_cpu_only(trimmed) {
                        cpu_only_clone.store(true, Ordering::Relaxed);
                    }
                    let mut guard = tail_clone.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.len() >= MAX_STDERR_LINES {
                        guard.pop_front();
                    }
                    guard.push_back(trimmed.to_string());
                }
            });
    }

    let effective_gpu = use_gpu && config.gpu_layers != Some(0);
    let mut sidecar = LlamaSidecar {
        process,
        port,
        context_size: config.context_size,
        model_alias: config.model_alias.clone(),
        used_gpu: effective_gpu,
        stderr_tail,
    };

    if let Err(err) = wait_for_health(
        &mut sidecar,
        config.health_timeout,
        config.health_loading_ceiling,
        cancel_flag,
    ) {
        sidecar.stop();
        return Err(err);
    }

    if sidecar.used_gpu && !saw_cpu_only_stderr.load(Ordering::Relaxed) {
        // Brief pause so the stderr reader thread can drain early startup warnings.
        thread::sleep(Duration::from_millis(20));
    }
    if sidecar.used_gpu
        && (saw_cpu_only_stderr.load(Ordering::Relaxed)
            || stderr_indicates_cpu_only(&sidecar.recent_stderr()))
    {
        sidecar.used_gpu = false;
    }

    Ok(sidecar)
}

fn pick_free_loopback_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Failed to allocate loopback port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed to read allocated loopback port: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

pub(crate) fn is_health_loading_response(status: u16, body: &str) -> bool {
    status == 503 && (body.trim().is_empty() || body.to_ascii_lowercase().contains("loading"))
}

fn wait_for_health(
    sidecar: &mut LlamaSidecar,
    timeout: Duration,
    loading_ceiling: Duration,
    cancel_flag: &AtomicBool,
) -> Result<(), String> {
    let health_url = format!("http://127.0.0.1:{}/health", sidecar.port);
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_millis(500)))
        .timeout_global(Some(Duration::from_secs(1)))
        .http_status_as_error(false)
        .build()
        .into();

    let started = Instant::now();
    let base_deadline = started + timeout;
    let loading_deadline = started + loading_ceiling.max(timeout);
    let mut saw_loading_503 = false;
    loop {
        if cancel_flag.load(Ordering::Relaxed) {
            return Err("Startup cancelled.".to_string());
        }

        match sidecar.process.try_wait() {
            Ok(Some(status)) => {
                // Brief pause so the stderr reader thread can flush the final lines.
                thread::sleep(Duration::from_millis(40));
                let tail = format_stderr_snippet(&sidecar.recent_stderr());
                return Err(format!(
                    "llama-server exited early ({}){tail}",
                    format_exit_status(status)
                ));
            }
            Ok(None) => {}
            Err(e) => {
                return Err(format!("Failed polling llama-server status: {e}"));
            }
        }

        if let Ok(mut resp) = agent.get(&health_url).call() {
            let status = resp.status().as_u16();
            if status == 200 {
                return Ok(());
            }
            if status == 503 {
                let body = resp.body_mut().read_to_string().unwrap_or_default();
                if is_health_loading_response(status, &body) {
                    saw_loading_503 = true;
                }
            }
        }

        let effective_deadline = if saw_loading_503 {
            loading_deadline
        } else {
            base_deadline
        };
        if Instant::now() >= effective_deadline {
            let tail = format_stderr_snippet(&sidecar.recent_stderr());
            if saw_loading_503 {
                let waited = started.elapsed().as_secs().max(1);
                return Err(format!(
                    "Timed out while loading the model after {waited}s (llama-server was still loading). Try a smaller model{tail}"
                ));
            }
            return Err(format!(
                "Timed out waiting for llama-server /health after {}s{tail}",
                timeout.as_secs()
            ));
        }

        thread::sleep(Duration::from_millis(100));
    }
}

fn format_stderr_snippet(stderr: &str) -> String {
    let lines: Vec<&str> = stderr
        .lines()
        .rev()
        .take(5)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    if lines.is_empty() {
        String::new()
    } else {
        format!(": {}", lines.join(" | "))
    }
}

/// Best-effort termination of all registered sidecar/managed child processes
/// (delegates to [`crate::process_guard::kill_all_active_children`]).
pub fn kill_all_active_sidecars() {
    kill_all_active_children();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coach::{
        assemble_prompt, fetch_local_models, stream_local_chat, CoachMode, CoachPromptContext,
    };
    use std::fs;
    use std::process::Command;

    const FAKE_LLAMA_SERVER_SRC: &str = r##"
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn main() {
    let server_started = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--list-devices") {
        std::process::exit(1);
    }
    let mut port: u16 = 0;
    let mut ngl: i32 = 0;
    let mut alias = String::from("fake-model");
    let mut model_path = String::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--port" => {
                i += 1;
                port = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0);
            }
            "-ngl" => {
                i += 1;
                ngl = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0);
            }
            "-a" => {
                i += 1;
                if let Some(a) = args.get(i) {
                    alias = a.clone();
                }
            }
            "-m" => {
                i += 1;
                if let Some(m) = args.get(i) {
                    model_path = m.clone();
                }
            }
            _ => {}
        }
        i += 1;
    }

    // Special model file markers let tests simulate GPU failure or fatal crash.
    let marker = std::fs::read_to_string(&model_path).unwrap_or_default();
    if marker.contains("FAIL_ALWAYS") {
        eprintln!("simulated fatal engine error");
        std::process::exit(2);
    }
    if marker.contains("FAIL_GPU") && ngl > 0 {
        eprintln!("simulated vulkan/metal init error");
        std::process::exit(3);
    }
    if marker.contains("WARN_NO_GPU") && ngl > 0 {
        eprintln!("warning: no usable GPU found, --gpu-layers option will be ignored");
        eprintln!("warning: one possible reason is that llama.cpp was compiled without GPU support");
        // Emit >45 subsequent lines so tests verify detection survives ring-buffer eviction.
        for n in 0..50 {
            eprintln!("0.00.{n:03}.000 I srv loading tensor layer {n}");
        }
    }
    let loading_duration = marker
        .lines()
        .find_map(|line| line.strip_prefix("SLOW_LOADING_MS:"))
        .and_then(|ms| ms.trim().parse::<u64>().ok())
        .map(Duration::from_millis);
    let loading_hits_needed: usize = if marker.contains("LOADING_FOREVER") {
        usize::MAX
    } else if loading_duration.is_some() {
        2
    } else if marker.contains("SLOW_LOADING") {
        9
    } else {
        1
    };

    let listener = TcpListener::bind(("127.0.0.1", port)).expect("bind fake server");
    let health_hits = AtomicUsize::new(0);
    for stream in listener.incoming().flatten() {
        let mut s = stream;
        let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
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
            match s.read(&mut buf) {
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
        let req = String::from_utf8_lossy(&data);
        if req.starts_with("GET /health") {
            let hit = health_hits.fetch_add(1, Ordering::Relaxed);
            let still_loading = hit < loading_hits_needed
                || loading_duration.is_some_and(|d| server_started.elapsed() < d);
            if still_loading {
                let body = r#"{"error":{"code":503,"message":"Loading model","type":"unavailable_error"}}"#;
                let resp = format!(
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = s.write_all(resp.as_bytes());
            } else {
                let body = r#"{"status":"ok"}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = s.write_all(resp.as_bytes());
            }
        } else if req.starts_with("GET /v1/models") {
            let body = format!(r#"{{"object":"list","data":[{{"id":"{}"}}]}}"#, alias);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = s.write_all(resp.as_bytes());
        } else if req.starts_with("POST /v1/chat/completions") {
            let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello from fake sidecar!\"}}]}\n\ndata: [DONE]\n\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            let _ = s.write_all(resp.as_bytes());
        }
        let _ = s.flush();
    }
}
"##;

    fn build_fake_server_binary() -> PathBuf {
        static BIN: OnceLock<PathBuf> = OnceLock::new();
        BIN.get_or_init(|| {
            let dir =
                std::env::temp_dir().join(format!("hipparchia-fake-llama-{}", std::process::id()));
            fs::create_dir_all(&dir).expect("create fake server dir");
            let src = dir.join("fake_llama_server.rs");
            let exe = dir.join(llama_server_exe_name());
            fs::write(&src, FAKE_LLAMA_SERVER_SRC).expect("write fake server src");
            let status = Command::new("rustc")
                .arg("-O")
                .arg(&src)
                .arg("-o")
                .arg(&exe)
                .status()
                .expect("run rustc for fake server");
            assert!(status.success(), "fake llama-server failed to compile");
            // Warm up the freshly compiled binary once so first-launch OS/AV scanning
            // does not consume a test's health-check timeout budget.
            let _ = Command::new(&exe)
                .arg("--list-devices")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            exe
        })
        .clone()
    }

    #[cfg(unix)]
    fn pid_is_alive(pid: u32) -> bool {
        let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
        if rc == 0 {
            return true;
        }
        let err = std::io::Error::last_os_error();
        err.raw_os_error() == Some(libc::EPERM)
    }

    #[cfg(windows)]
    fn pid_is_alive(pid: u32) -> bool {
        use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
        use windows_sys::Win32::System::Threading::{
            GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if handle.is_null() {
                return false;
            }
            let mut code: u32 = 0;
            let ok = GetExitCodeProcess(handle, &mut code);
            CloseHandle(handle);
            ok != 0 && code == STILL_ACTIVE as u32
        }
    }

    #[test]
    fn discover_llama_server_handles_macos_windows_and_linux_layouts() {
        let bin_name = llama_server_exe_name();

        // macOS .app bundle: Contents/Resources/llama/llama-server
        let temp_mac = tempfile::tempdir().expect("tempdir");
        let mac_exe = temp_mac
            .path()
            .join("Hipparchia Editor.app/Contents/MacOS/hipparchia-editor");
        let mac_llama = temp_mac
            .path()
            .join("Hipparchia Editor.app/Contents/Resources/llama")
            .join(bin_name);
        fs::create_dir_all(mac_exe.parent().unwrap()).unwrap();
        fs::create_dir_all(mac_llama.parent().unwrap()).unwrap();
        fs::write(&mac_llama, b"fake").unwrap();
        assert_eq!(discover_llama_server_from_exe(&mac_exe), Some(mac_llama));

        // macOS Contents/MacOS/llama-server direct placement takes priority over Resources
        let mac_direct = mac_exe.parent().unwrap().join(bin_name);
        fs::write(&mac_direct, b"fake-direct").unwrap();
        assert_eq!(discover_llama_server_from_exe(&mac_exe), Some(mac_direct));

        // Portable Windows/Linux layout: <exe_dir>/llama/llama-server[.exe]
        let temp_port = tempfile::tempdir().expect("tempdir");
        let port_exe = temp_port.path().join("hipparchia-editor");
        let port_llama = temp_port.path().join("llama").join(bin_name);
        fs::create_dir_all(port_llama.parent().unwrap()).unwrap();
        fs::write(&port_llama, b"fake").unwrap();
        assert_eq!(discover_llama_server_from_exe(&port_exe), Some(port_llama));

        // Dev build without bundled llama-server returns None
        let temp_dev = tempfile::tempdir().expect("tempdir");
        let dev_exe = temp_dev.path().join("target/debug/hipparchia-editor");
        assert_eq!(discover_llama_server_from_exe(&dev_exe), None);
    }

    #[test]
    fn sidecar_lifecycle_start_health_chat_stop_and_no_orphan() {
        let fake_bin = build_fake_server_binary();
        let temp = tempfile::tempdir().expect("tempdir");
        let fake_model = temp.path().join("ok.gguf");
        fs::write(&fake_model, "OK").unwrap();

        let cfg = SidecarStartConfig {
            binary_path: fake_bin,
            model_path: fake_model,
            model_alias: "qwen2.5-coder-0.5b".to_string(),
            context_size: 4096,
            try_gpu_first: false,
            gpu_layers: None,
            health_timeout: Duration::from_secs(15),
            health_loading_ceiling: Duration::from_secs(15),
        };
        let cancel = AtomicBool::new(false);
        let mut outcome = start_sidecar(&cfg, &cancel).expect("start fake sidecar");
        let pid = outcome.sidecar.pid();
        assert!(outcome.sidecar.is_running());
        assert!(pid_is_alive(pid));

        // Verify Coach HTTP client talks cleanly to the sidecar's OpenAI API.
        let endpoint = outcome.sidecar.endpoint();
        let models = fetch_local_models(&endpoint).expect("list models");
        assert_eq!(models, vec!["qwen2.5-coder-0.5b"]);

        let prompt = assemble_prompt(&CoachPromptContext {
            mode: CoachMode::Hint,
            question: "help".to_string(),
            sketch_source: "fn draw() {}".to_string(),
            diagnostics: Vec::new(),
            focused_diagnostic: None,
            history: Vec::new(),
        });
        let reply = stream_local_chat(&endpoint, "qwen2.5-coder-0.5b", &prompt, &cancel, |_| {})
            .expect("stream chat");
        assert_eq!(reply, "Hello from fake sidecar!");

        // Stop and verify no orphan process remains alive.
        outcome.sidecar.stop();
        assert!(!outcome.sidecar.is_running());
        thread::sleep(Duration::from_millis(50));
        assert!(
            !pid_is_alive(pid),
            "sidecar PID {pid} must not remain alive after stop"
        );
    }

    #[test]
    fn sidecar_drop_stops_child_without_leaving_orphan() {
        let fake_bin = build_fake_server_binary();
        let temp = tempfile::tempdir().expect("tempdir");
        let fake_model = temp.path().join("ok.gguf");
        fs::write(&fake_model, "OK").unwrap();

        let cfg = SidecarStartConfig {
            binary_path: fake_bin,
            model_path: fake_model,
            model_alias: "drop-test".to_string(),
            context_size: 2048,
            try_gpu_first: false,
            gpu_layers: None,
            health_timeout: Duration::from_secs(15),
            health_loading_ceiling: Duration::from_secs(15),
        };
        let cancel = AtomicBool::new(false);
        let pid = {
            let outcome = start_sidecar(&cfg, &cancel).expect("start");
            let pid = outcome.sidecar.pid();
            assert!(pid_is_alive(pid));
            pid
        };
        thread::sleep(Duration::from_millis(50));
        assert!(
            !pid_is_alive(pid),
            "sidecar PID {pid} must be terminated on Drop"
        );
    }

    #[test]
    fn sidecar_falls_back_to_cpu_when_gpu_start_fails() {
        let fake_bin = build_fake_server_binary();
        let temp = tempfile::tempdir().expect("tempdir");
        let fake_model = temp.path().join("fail_gpu.gguf");
        fs::write(&fake_model, "FAIL_GPU").unwrap();

        let cfg = SidecarStartConfig {
            binary_path: fake_bin,
            model_path: fake_model,
            model_alias: "fallback-test".to_string(),
            context_size: 4096,
            try_gpu_first: true,
            gpu_layers: None,
            health_timeout: Duration::from_secs(15),
            health_loading_ceiling: Duration::from_secs(15),
        };
        let cancel = AtomicBool::new(false);
        let mut outcome = start_sidecar(&cfg, &cancel).expect("fallback to cpu");
        assert!(!outcome.used_gpu);
        assert!(outcome
            .gpu_fallback_note
            .as_deref()
            .is_some_and(|s| s.contains("CPU")));
        outcome.sidecar.stop();
    }

    #[test]
    fn sidecar_defaults_to_8192_context_single_slot_and_reasoning_off() {
        assert_eq!(DEFAULT_CONTEXT_SIZE, 8192);
        let cfg = SidecarStartConfig::new(
            PathBuf::from("/app/llama-server"),
            PathBuf::from("/models/gemma-4-e2b.gguf"),
            "gemma-4-e2b".to_string(),
        );
        assert_eq!(cfg.context_size, 8192);

        let gpu_args: Vec<String> = build_sidecar_args(&cfg, 18080, true)
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert!(
            gpu_args.windows(2).any(|w| w == ["-c", "8192"]),
            "args: {gpu_args:?}"
        );
        assert!(
            gpu_args.windows(2).any(|w| w == ["-np", "1"]),
            "args: {gpu_args:?}"
        );
        assert!(
            gpu_args.windows(2).any(|w| w == ["--reasoning", "off"]),
            "args: {gpu_args:?}"
        );
        assert!(
            gpu_args.iter().any(|a| a == "--no-webui"),
            "args: {gpu_args:?}"
        );
        assert!(
            gpu_args.windows(2).any(|w| w == ["-ngl", "99"]),
            "args: {gpu_args:?}"
        );

        let cpu_args: Vec<String> = build_sidecar_args(&cfg, 18080, false)
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert!(
            cpu_args.windows(2).any(|w| w == ["-np", "1"]),
            "args: {cpu_args:?}"
        );
        assert!(
            cpu_args.windows(2).any(|w| w == ["--reasoning", "off"]),
            "args: {cpu_args:?}"
        );
        assert!(
            cpu_args.windows(2).any(|w| w == ["-ngl", "0"]),
            "args: {cpu_args:?}"
        );
        assert!(
            cpu_args.windows(2).any(|w| w == ["--device", "none"]),
            "args: {cpu_args:?}"
        );
    }

    #[test]
    fn sidecar_surfaces_clear_error_when_binary_crashes() {
        let fake_bin = build_fake_server_binary();
        let temp = tempfile::tempdir().expect("tempdir");
        let fake_model = temp.path().join("crash.gguf");
        fs::write(&fake_model, "FAIL_ALWAYS").unwrap();

        let cfg = SidecarStartConfig {
            binary_path: fake_bin,
            model_path: fake_model,
            model_alias: "crash-test".to_string(),
            context_size: 4096,
            try_gpu_first: true,
            gpu_layers: None,
            health_timeout: Duration::from_secs(15),
            health_loading_ceiling: Duration::from_secs(15),
        };
        let cancel = AtomicBool::new(false);
        let err = start_sidecar(&cfg, &cancel).expect_err("expected failure");
        assert!(err.contains("simulated fatal engine error"), "got: {err}");
    }

    #[test]
    #[ignore = "downloads 469 MB GGUF model and drives real bundled llama-server headlessly"]
    fn live_builtin_coach_end_to_end_hint_explain_code() {
        use crate::coach::{compile_candidate_sketch, verify_code_fix_with, CodeVerifyResult};
        use crate::coach_models::{
            download_model_with_progress, find_builtin_model, remove_downloaded_model,
        };
        use crate::compiler::CompilerConfig;
        use crate::diagnostics::{CompilerDiagnostic, DiagnosticSeverity};
        use crate::toolchain::{ToolchainResolver, ToolchainStatus};

        let server_bin = discover_llama_server()
            .expect("bundled llama-server must be discoverable relative to executable or HIPPARCHIA_LLAMA_SERVER");
        eprintln!(
            "[live-check] discovered llama-server at {}",
            server_bin.display()
        );

        let model_id = std::env::var("HIPPARCHIA_LIVE_MODEL")
            .unwrap_or_else(|_| "qwen2.5-coder-0.5b".to_string());
        let model = find_builtin_model(&model_id)
            .unwrap_or_else(|| panic!("model '{model_id}' not found in catalogue"));
        eprintln!(
            "[live-check] testing model {} ({})",
            model.id, model.filename
        );
        let temp = tempfile::tempdir().expect("tempdir");
        let models_dir = temp.path().join("models");
        let cancel = AtomicBool::new(false);

        let mut last_pct = 0u64;
        let model_path = download_model_with_progress(&models_dir, model, &cancel, |p| {
            if let Some(pct) = (p.downloaded_bytes.saturating_mul(100)).checked_div(p.total_bytes) {
                if pct >= last_pct + 20 || pct == 100 {
                    eprintln!(
                        "[live-check] download {pct}% ({} / {} bytes)",
                        p.downloaded_bytes, p.total_bytes
                    );
                    last_pct = pct;
                }
            }
        })
        .expect("verified download of 0.5B GGUF");
        assert!(model_path.is_file());

        let cfg = SidecarStartConfig::new(server_bin, model_path.clone(), model.id.to_string());
        let mut outcome = start_sidecar(&cfg, &cancel).expect("start real llama-server");
        let pid = outcome.sidecar.pid();
        let endpoint = outcome.sidecar.endpoint();
        eprintln!(
            "[live-check] sidecar ready at {endpoint} (pid={pid}, used_gpu={})",
            outcome.used_gpu
        );

        let models = fetch_local_models(&endpoint).expect("GET /v1/models");
        eprintln!("[live-check] /v1/models => {models:?}");
        assert!(!models.is_empty());

        let broken_sketch = "use hipparchia::prelude::*;\n\nfn draw() {\n    background(0);\n    fill(127);\n    rect(10, 20, 30, 40);\n}\n\nsketch!(fn draw);\n";
        let diag = CompilerDiagnostic {
            severity: DiagnosticSeverity::Error,
            code: Some("E0308".to_string()),
            message: "mismatched types".to_string(),
            label: Some("expected `f32`, found integer".to_string()),
            notes: vec!["help: use a float literal: `10.0`".to_string()],
            line_start: 6,
            line_end: 6,
            column_start: 10,
            column_end: 12,
            rendered: String::new(),
        };

        let toolchain = match ToolchainResolver::default().resolve() {
            ToolchainStatus::Ready(tc) => tc,
            other => panic!("expected wasm32 toolchain, got: {other:?}"),
        };
        let compiler_cfg = CompilerConfig {
            cache_root: temp.path().join("cache"),
            ..CompilerConfig::default()
        };

        for mode in CoachMode::ALL {
            let prompt = assemble_prompt(&CoachPromptContext {
                mode,
                question: String::new(),
                sketch_source: broken_sketch.to_string(),
                diagnostics: vec![diag.clone()],
                focused_diagnostic: Some(diag.clone()),
                history: Vec::new(),
            });
            let reply = stream_local_chat(&endpoint, model.id, &prompt, &cancel, |_| {})
                .unwrap_or_else(|e| panic!("{mode:?} chat failed: {e}"));
            assert!(
                !reply.trim().is_empty(),
                "{mode:?} returned an empty response"
            );
            eprintln!(
                "\n=== {mode:?} ({} chars) ===\n{}\n",
                reply.len(),
                reply.trim()
            );

            if mode == CoachMode::Code {
                let verify = verify_code_fix_with(&reply, |candidate| {
                    compile_candidate_sketch(&toolchain, &compiler_cfg, candidate)
                });
                eprintln!("[live-check] CODE compile gate result: {verify:?}");
                assert!(matches!(
                    verify,
                    CodeVerifyResult::Verified { .. } | CodeVerifyResult::NoBuildingFix { .. }
                ));
            }
        }

        outcome.sidecar.stop();
        thread::sleep(Duration::from_millis(100));
        assert!(
            !pid_is_alive(pid),
            "real llama-server PID {pid} must exit cleanly on stop"
        );

        remove_downloaded_model(&models_dir, model).expect("delete downloaded model");
        assert!(
            !model_path.exists(),
            "downloaded model file must be deleted"
        );
        eprintln!(
            "[live-check] stopped llama-server (no orphan) and deleted {} model",
            model.id
        );
    }

    #[test]
    fn gpu_vram_detection_parses_recorded_llama_list_devices_and_gates_qwen4() {
        use crate::coach_models::visible_builtin_models_for_gpu;

        // 1. RTX 5090 32 GB (actual b13146 output) -> shown
        let rtx5090 =
            "Available devices:\n  CUDA0: NVIDIA GeForce RTX 5090 (32579 MiB, 30991 MiB free)\n";
        let vram_5090 = parse_llama_list_devices_max_vram_mib(rtx5090);
        assert_eq!(vram_5090, Some(32_579));
        assert!(visible_builtin_models_for_gpu(false, vram_5090)
            .iter()
            .any(|m| m.id == "qwen4-35b-a3b"));

        // 2. 24 GB GPU -> hidden
        let gpu24 =
            "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 23800 MiB free)\n";
        let vram_24 = parse_llama_list_devices_max_vram_mib(gpu24);
        assert_eq!(vram_24, Some(24_564));
        assert!(!visible_builtin_models_for_gpu(false, vram_24)
            .iter()
            .any(|m| m.id == "qwen4-35b-a3b"));

        // 3. M4 Pro 24 GB Mac (Metal recommended working-set size ~16 GiB) -> hidden
        let m4_pro_24 = "Available devices:\n  MTL0: Apple M4 Pro (16384 MiB, 16384 MiB free)\n";
        let vram_m4_24 = parse_llama_list_devices_max_vram_mib(m4_pro_24);
        assert_eq!(vram_m4_24, Some(16_384));
        assert!(!visible_builtin_models_for_gpu(false, vram_m4_24)
            .iter()
            .any(|m| m.id == "qwen4-35b-a3b"));

        // 4. 64 GB Mac (Metal recommended working-set size ~48 GiB) -> shown
        let mac_64 = "Available devices:\n  MTL0: Apple M3 Max (49152 MiB, 49152 MiB free)\n";
        let vram_mac_64 = parse_llama_list_devices_max_vram_mib(mac_64);
        assert_eq!(vram_mac_64, Some(49_152));
        assert!(visible_builtin_models_for_gpu(false, vram_mac_64)
            .iter()
            .any(|m| m.id == "qwen4-35b-a3b"));

        // 5. Parse failure / CPU-only / empty -> hidden
        for bad in [
            "",
            "error: unknown argument --list-devices\n",
            "Available devices:\n  CPU0: Apple Silicon (65536 MiB, 32000 MiB free)\n",
            "Available devices:\n",
        ] {
            let parsed = parse_llama_list_devices_max_vram_mib(bad);
            assert_eq!(parsed, None, "expected None for: {bad:?}");
            assert!(!visible_builtin_models_for_gpu(false, parsed)
                .iter()
                .any(|m| m.id == "qwen4-35b-a3b"));
        }
    }

    #[test]
    fn cpu_only_detection_from_sample_stderr_and_list_devices() {
        let debian_stderr = "\
warning: no usable GPU found, --gpu-layers option will be ignored
warning: one possible reason is that llama.cpp was compiled without GPU support
0.00.294.345 I srv  server_run_i: model loaded
0.00.295.435 I srv  server_on_li: listening on http://127.0.0.1:18084
";
        assert!(stderr_indicates_cpu_only(debian_stderr));
        assert!(stderr_indicates_cpu_only(
            "ggml_vulkan: Found 0 Vulkan devices"
        ));
        assert!(!stderr_indicates_cpu_only(
            "ggml_vulkan: Found 1 Vulkan devices:\n  Vulkan0: AMD Radeon RX 7800 XT"
        ));

        assert_eq!(
            parse_llama_list_devices_probe(
                "Available devices:\n  Vulkan0: Intel HD 620 (4096 MiB, 3800 MiB free)\n",
                true
            ),
            LlamaDeviceProbe::HasGpu {
                max_vram_mib: Some(4096)
            }
        );
        assert_eq!(
            parse_llama_list_devices_probe("Available devices:\n", true),
            LlamaDeviceProbe::NoGpu
        );
        assert_eq!(
            parse_llama_list_devices_probe(
                "Available devices:\n  CPU0: Intel Core i5 (8192 MiB, 4096 MiB free)\n",
                true
            ),
            LlamaDeviceProbe::NoGpu
        );
        assert_eq!(
            parse_llama_list_devices_probe("Available devices:\n", false),
            LlamaDeviceProbe::Unknown
        );
        assert_eq!(
            parse_llama_list_devices_probe("error: unknown flag\n", true),
            LlamaDeviceProbe::Unknown
        );
    }

    #[test]
    fn sidecar_marks_cpu_when_gpu_start_logs_no_usable_gpu_warning() {
        let fake_bin = build_fake_server_binary();
        let temp = tempfile::tempdir().expect("tempdir");
        let fake_model = temp.path().join("warn_no_gpu.gguf");
        fs::write(&fake_model, "WARN_NO_GPU").unwrap();

        let cfg = SidecarStartConfig {
            binary_path: fake_bin,
            model_path: fake_model,
            model_alias: "cpu-honest-test".to_string(),
            context_size: 4096,
            try_gpu_first: true,
            gpu_layers: None,
            health_timeout: Duration::from_secs(15),
            health_loading_ceiling: Duration::from_secs(15),
        };
        let cancel = AtomicBool::new(false);
        let mut outcome = start_sidecar(&cfg, &cancel).expect("start sidecar");
        assert!(
            !outcome.used_gpu && !outcome.sidecar.used_gpu(),
            "sidecar must report CPU when stderr says no usable GPU found"
        );
        outcome.sidecar.stop();
    }

    #[cfg(unix)]
    #[test]
    fn sidecar_uses_cpu_args_directly_when_list_devices_reports_no_gpu() {
        use std::os::unix::fs::PermissionsExt;

        let fake_bin = build_fake_server_binary();
        let temp = tempfile::tempdir().expect("tempdir");
        let fake_model = temp.path().join("ok.gguf");
        fs::write(&fake_model, "OK").unwrap();

        let args_log = temp.path().join("invoked_args.txt");
        let wrapper = temp.path().join("llama-server");
        let script = format!(
            "#!/bin/sh\nif [ \"$1\" = \"--list-devices\" ]; then\n  printf 'Available devices:\\n'\n  exit 0\nfi\nprintf '%s\\n' \"$@\" > \"{}\"\nexec \"{}\" \"$@\"\n",
            args_log.display(),
            fake_bin.display()
        );
        fs::write(&wrapper, script).unwrap();
        let mut perms = fs::metadata(&wrapper).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&wrapper, perms).unwrap();

        let cfg = SidecarStartConfig {
            binary_path: wrapper,
            model_path: fake_model,
            model_alias: "no-gpu-list-test".to_string(),
            context_size: 4096,
            try_gpu_first: true,
            gpu_layers: None,
            health_timeout: Duration::from_secs(15),
            health_loading_ceiling: Duration::from_secs(15),
        };
        let cancel = AtomicBool::new(false);
        let mut outcome = start_sidecar(&cfg, &cancel).expect("start cpu sidecar");
        assert!(!outcome.used_gpu);
        let recorded = fs::read_to_string(&args_log).expect("read recorded args");
        let lines: Vec<&str> = recorded.lines().collect();
        assert!(
            lines.windows(2).any(|w| w == ["-ngl", "0"]),
            "args: {lines:?}"
        );
        assert!(
            lines.windows(2).any(|w| w == ["--device", "none"]),
            "args: {lines:?}"
        );
        outcome.sidecar.stop();
    }

    #[test]
    fn sidecar_health_waits_through_503_loading_up_to_ceiling() {
        assert!(DEFAULT_HEALTH_TIMEOUT >= Duration::from_secs(90));
        assert!(DEFAULT_HEALTH_LOADING_CEILING >= DEFAULT_HEALTH_TIMEOUT);
        assert!(is_health_loading_response(
            503,
            r#"{"error":{"code":503,"message":"Loading model"}}"#
        ));
        assert!(!is_health_loading_response(500, "internal error"));

        let fake_bin = build_fake_server_binary();
        let temp = tempfile::tempdir().expect("tempdir");

        // 1. Slow 503 Loading model that finishes after base health_timeout but before loading ceiling.
        // Keep health_timeout well above Windows process-spawn + loopback connect-retry latency
        // (500ms connect timeout) so the first 503 always arrives before the base deadline.
        let slow_model = temp.path().join("slow.gguf");
        fs::write(&slow_model, "SLOW_LOADING_MS:3600").unwrap();
        let slow_cfg = SidecarStartConfig {
            binary_path: fake_bin.clone(),
            model_path: slow_model,
            model_alias: "slow-loading".to_string(),
            context_size: 2048,
            try_gpu_first: false,
            gpu_layers: None,
            health_timeout: Duration::from_secs(3),
            health_loading_ceiling: Duration::from_secs(12),
        };
        let cancel = AtomicBool::new(false);
        let started = Instant::now();
        let mut outcome =
            start_sidecar(&slow_cfg, &cancel).expect("should wait through 503 loading");
        assert!(
            started.elapsed() >= slow_cfg.health_timeout,
            "expected startup to wait past base health_timeout via 503 loading"
        );
        outcome.sidecar.stop();

        // 2. Permanent 503 Loading model hits ceiling and returns a clear message.
        let forever_model = temp.path().join("forever.gguf");
        fs::write(&forever_model, "LOADING_FOREVER").unwrap();
        let forever_cfg = SidecarStartConfig {
            binary_path: fake_bin,
            model_path: forever_model,
            model_alias: "loading-forever".to_string(),
            context_size: 2048,
            try_gpu_first: false,
            gpu_layers: None,
            health_timeout: Duration::from_secs(3),
            health_loading_ceiling: Duration::from_secs(4),
        };
        let err = start_sidecar(&forever_cfg, &cancel).expect_err("expected loading timeout");
        assert!(
            err.contains("still loading") && err.contains("smaller model"),
            "got: {err}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn sidecar_check_unexpected_exit_reports_signal_and_stderr() {
        let fake_bin = build_fake_server_binary();
        let temp = tempfile::tempdir().expect("tempdir");
        let fake_model = temp.path().join("warn_no_gpu.gguf");
        fs::write(&fake_model, "WARN_NO_GPU").unwrap();

        let cfg = SidecarStartConfig {
            binary_path: fake_bin,
            model_path: fake_model,
            model_alias: "crash-signal-test".to_string(),
            context_size: 2048,
            try_gpu_first: true,
            gpu_layers: None,
            health_timeout: Duration::from_secs(15),
            health_loading_ceiling: Duration::from_secs(15),
        };
        let cancel = AtomicBool::new(false);
        let mut outcome = start_sidecar(&cfg, &cancel).expect("start sidecar");
        assert!(outcome.sidecar.check_unexpected_exit().is_none());

        // Simulate Linux OOM killer (SIGKILL).
        let pid = outcome.sidecar.pid() as libc::pid_t;
        unsafe {
            libc::kill(pid, libc::SIGKILL);
        }
        let report = outcome
            .sidecar
            .check_unexpected_exit_with_grace(Duration::from_secs(2))
            .expect("expected crash report after SIGKILL");
        assert!(
            report.status_summary.contains("SIGKILL"),
            "got: {}",
            report.status_summary
        );
        assert!(
            !report.stderr_tail.is_empty(),
            "expected captured stderr tail"
        );
        assert!(!outcome.sidecar.is_running());
    }

    #[test]
    fn diagnose_probe_failure_names_missing_libs_and_glibc_versions() {
        let gomp = diagnose_llama_probe_failure(
            Some(127),
            "./llama-server: error while loading shared libraries: libgomp.so.1: cannot open shared object file: No such file or directory",
        );
        assert!(gomp.contains("libgomp.so.1"), "got: {gomp}");
        assert!(gomp.contains("libgomp1"), "got: {gomp}");
        assert!(gomp.contains("My own server"), "got: {gomp}");

        let ssl = diagnose_llama_probe_failure(
            Some(127),
            "./llama-server: error while loading shared libraries: libssl.so.3: cannot open shared object file: No such file or directory",
        );
        assert!(ssl.contains("libssl.so.3"), "got: {ssl}");
        assert!(ssl.contains("libssl3"), "got: {ssl}");
        assert!(ssl.contains("My own server"), "got: {ssl}");

        let glibc = diagnose_llama_probe_failure(
            Some(1),
            "./llama-server: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.34' not found (required by ./libllama.so.1)\n\
             ./llama-server: /lib/x86_64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.30' not found (required by ./libllama.so.1)",
        );
        assert!(glibc.contains("GLIBC_2.34"), "got: {glibc}");
        assert!(glibc.contains("GLIBCXX_3.4.30"), "got: {glibc}");
        assert!(glibc.contains("glibc 2.34"), "got: {glibc}");
        assert!(glibc.contains("My own server"), "got: {glibc}");
    }

    #[cfg(unix)]
    #[test]
    fn probe_llama_server_handles_fake_scripts_exit_0_exit_127_and_caching() {
        use std::os::unix::fs::PermissionsExt;
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "hipparchia-probe-test-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create probe test dir");

        let write_script = |name: &str, body: &str| -> PathBuf {
            let path = dir.join(name);
            fs::write(&path, body).expect("write fake script");
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755))
                .expect("chmod +x fake script");
            path
        };

        // 1. Healthy fake script: exit 0 and records invocation count for caching check.
        let counter_file = dir.join("ok-count.txt");
        let ok_script = write_script(
            "llama-server-ok",
            &format!(
                "#!/bin/sh\necho x >> \"{}\"\necho \"version: 1.1.1-dev (build 13146)\"\nexit 0\n",
                counter_file.display()
            ),
        );
        let first = probe_llama_server_cached(&ok_script);
        assert!(first.is_ready(), "expected Ready, got {first:?}");
        assert!(matches!(
            &first,
            LlamaProbeResult::Ready { version_output } if version_output.contains("build 13146")
        ));
        let second = probe_llama_server_cached(&ok_script);
        assert_eq!(first, second);
        let invocations = fs::read_to_string(&counter_file)
            .expect("read counter")
            .lines()
            .count();
        assert_eq!(
            invocations, 1,
            "cached probe should only run once per session"
        );

        // 2. Missing shared library fake script: exit 127 with typical ld.so stderr.
        let missing_lib_script = write_script(
            "llama-server-missing-gomp",
            "#!/bin/sh\necho \"llama-server: error while loading shared libraries: libgomp.so.1: cannot open shared object file: No such file or directory\" >&2\nexit 127\n",
        );
        let missing = probe_llama_server(&missing_lib_script);
        assert!(!missing.is_ready());
        let msg = missing
            .unavailable_message()
            .expect("expected unavailable message");
        assert!(msg.contains("libgomp.so.1"), "got: {msg}");
        assert!(msg.contains("libgomp1"), "got: {msg}");
        assert!(msg.contains("My own server"), "got: {msg}");

        // 3. Older glibc/libstdc++ fake script: exit 1 with symbol version errors.
        let old_glibc_script = write_script(
            "llama-server-old-glibc",
            "#!/bin/sh\necho \"llama-server: /lib/x86_64-linux-gnu/libc.so.6: version 'GLIBC_2.34' not found\" >&2\nexit 1\n",
        );
        let old_glibc = probe_llama_server(&old_glibc_script);
        let glibc_msg = old_glibc
            .unavailable_message()
            .expect("expected unavailable message");
        assert!(glibc_msg.contains("GLIBC_2.34"), "got: {glibc_msg}");
        assert!(glibc_msg.contains("glibc 2.34"), "got: {glibc_msg}");

        let _ = fs::remove_dir_all(&dir);
    }
}
