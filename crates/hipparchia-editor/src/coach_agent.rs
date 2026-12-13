//! Desktop-only CLI Agent edit mode (`[AGENT]`): Hipparchia's own per-turn MCP server.
//!
//! When an agent turn starts, Hipparchia starts a tiny MCP Streamable HTTP server
//! (JSON-RPC 2.0 over `POST`) on `127.0.0.1` with an ephemeral port and a random bearer
//! token. The CLI agent is launched with every built-in tool disabled and this server as
//! its only tool source, so everything it can do is one of five Rust functions:
//!
//! - `read_sketch`: the editor buffer snapshot taken when the turn started (line numbered).
//! - `list_diagnostics`: the current rustc and naga WGSL diagnostics.
//! - `lookup_hipparchia_docs(query)`: the API card plus the Coach's BM25 reference docs.
//! - `compile_sketch(candidate_source)`: compiles a candidate with the bundled toolchain.
//! - `propose_sketch_edit(new_source, summary)`: stores the candidate in an in-memory
//!   staging buffer and reports whether it builds.
//!
//! The server never sees the live editor buffer: it owns a copy, and a staged edit only
//! reaches the editor when the user reviews the diff and clicks `[APPLY]`.
//! Implemented with `std::net` + `serde_json` on `std::thread` (no async runtime).

use crate::coach::{lookup_hipparchia_docs, CandidateCheck};
use crate::coach_cli::{AgentLaunch, CliAgentBackend, CliAgentError, CliTurnRequest};
use crate::diagnostics::CompilerDiagnostic;
use serde_json::{json, Value};
use std::fmt;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// MCP server name the CLI agents see (tools appear as `hipparchia_*` / `mcp__hipparchia__*`).
pub const MCP_SERVER_NAME: &str = "hipparchia";
/// HTTP path of the MCP endpoint.
pub const MCP_PATH: &str = "/mcp";
/// The five tools exposed to the agent, in `tools/list` order.
pub const AGENT_TOOL_NAMES: [&str; 5] = [
    "read_sketch",
    "list_diagnostics",
    "lookup_hipparchia_docs",
    "compile_sketch",
    "propose_sketch_edit",
];
/// MCP protocol revisions this server understands (newest first).
const SUPPORTED_PROTOCOL_VERSIONS: [&str; 4] =
    ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
/// Largest candidate sketch accepted by `compile_sketch` / `propose_sketch_edit`.
pub const MAX_CANDIDATE_BYTES: usize = 256 * 1024;
/// Maximum diagnostics listed in one tool result.
const MAX_DIAGNOSTICS_IN_RESULT: usize = 12;

/// Hard limits applied to every agent turn's MCP server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McpLimits {
    /// Maximum HTTP request body size in bytes.
    pub max_body_bytes: usize,
    /// Maximum size of the HTTP request line plus headers in bytes.
    pub max_header_bytes: usize,
    /// Maximum `tools/call` requests per turn.
    pub max_tool_calls: usize,
    /// Maximum simultaneously open connections.
    pub max_connections: usize,
    /// Socket read/write timeout per connection.
    pub io_timeout: Duration,
}

impl Default for McpLimits {
    fn default() -> Self {
        Self {
            max_body_bytes: 1024 * 1024,
            max_header_bytes: 16 * 1024,
            max_tool_calls: 40,
            max_connections: 8,
            io_timeout: Duration::from_secs(10),
        }
    }
}

/// Compiles a candidate sketch and returns structured diagnostics. Injected so tests can
/// run without a Rust toolchain.
pub type CandidateCompiler = Arc<dyn Fn(&str) -> CandidateCheck + Send + Sync>;

/// Everything the agent's tools may read, captured when the turn starts.
#[derive(Clone)]
pub struct AgentToolbox {
    pub sketch_title: String,
    pub sketch_source: String,
    pub unsaved: bool,
    pub read_only_example: bool,
    pub diagnostics: Vec<CompilerDiagnostic>,
    pub compiler: CandidateCompiler,
}

impl fmt::Debug for AgentToolbox {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentToolbox")
            .field("sketch_title", &self.sketch_title)
            .field("sketch_bytes", &self.sketch_source.len())
            .field("unsaved", &self.unsaved)
            .field("read_only_example", &self.read_only_example)
            .field("diagnostics", &self.diagnostics.len())
            .finish_non_exhaustive()
    }
}

/// The latest edit the agent proposed, held in memory until the user applies or rejects it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedEdit {
    pub source: String,
    pub summary: String,
    pub check: CandidateCheck,
}

/// One tool call the agent made, shown live in the Coach panel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentToolActivity {
    ReadSketch,
    ListedDiagnostics { count: usize },
    CheckedDocs { query: String },
    Compiled { builds: bool, errors: usize },
    ProposedEdit { builds: bool, errors: usize },
    CallLimitReached { limit: usize },
}

impl AgentToolActivity {
    /// Short plain-language line for the Coach activity list.
    pub fn line(&self) -> String {
        match self {
            Self::ReadSketch => "read the sketch".to_string(),
            Self::ListedDiagnostics { count } => match count {
                0 => "checked problems: none".to_string(),
                1 => "checked problems: 1".to_string(),
                n => format!("checked problems: {n}"),
            },
            Self::CheckedDocs { query } => {
                let q: String = query.chars().take(60).collect();
                format!("checked docs: {q}")
            }
            Self::Compiled { builds: true, .. } => "compiled: builds".to_string(),
            Self::Compiled { errors, .. } => format!("compiled: {}", plural_errors(*errors)),
            Self::ProposedEdit { builds: true, .. } => "proposed edit: builds".to_string(),
            Self::ProposedEdit { errors, .. } => {
                format!("proposed edit: does not build ({})", plural_errors(*errors))
            }
            Self::CallLimitReached { limit } => {
                format!("stopped: tool call limit ({limit}) reached")
            }
        }
    }
}

fn plural_errors(n: usize) -> String {
    if n == 1 {
        "1 error".to_string()
    } else {
        format!("{n} errors")
    }
}

/// Callback receiving live tool activity.
pub type ActivitySink = Box<dyn Fn(AgentToolActivity) + Send + Sync>;

/// Generates a random 256-bit bearer token (hex) from the operating system RNG.
fn generate_token() -> io::Result<String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|e| io::Error::other(e.to_string()))?;
    let mut out = String::with_capacity(64);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    Ok(out)
}

/// Compares two byte strings in constant time with respect to their content.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Returns `true` only for loopback peers (`127.0.0.0/8`, `::1`, IPv4-mapped loopback).
pub fn is_loopback_peer(peer: &SocketAddr) -> bool {
    match peer {
        SocketAddr::V4(v4) => v4.ip().is_loopback(),
        SocketAddr::V6(v6) => {
            v6.ip().is_loopback() || v6.ip().to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
    }
}

struct ServerShared {
    token: String,
    toolbox: AgentToolbox,
    limits: McpLimits,
    staged: Mutex<Option<StagedEdit>>,
    tool_calls: AtomicUsize,
    limit_reported: AtomicBool,
    active_connections: AtomicUsize,
    compile_lock: Mutex<()>,
    on_activity: ActivitySink,
}

/// Running per-turn MCP server. Dropping the handle stops it.
pub struct McpServerHandle {
    addr: SocketAddr,
    shared: Arc<ServerShared>,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl fmt::Debug for McpServerHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Never print the bearer token.
        f.debug_struct("McpServerHandle")
            .field("addr", &self.addr)
            .field("token", &"[REDACTED]")
            .field("stopped", &self.stop.load(Ordering::Relaxed))
            .finish()
    }
}

impl McpServerHandle {
    /// Binds `127.0.0.1:0` and starts serving `toolbox` on a background thread.
    pub fn start(
        toolbox: AgentToolbox,
        limits: McpLimits,
        on_activity: ActivitySink,
    ) -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;
        let shared = Arc::new(ServerShared {
            token: generate_token()?,
            toolbox,
            limits,
            staged: Mutex::new(None),
            tool_calls: AtomicUsize::new(0),
            limit_reported: AtomicBool::new(false),
            active_connections: AtomicUsize::new(0),
            compile_lock: Mutex::new(()),
            on_activity,
        });
        let stop = Arc::new(AtomicBool::new(false));

        let shared_c = Arc::clone(&shared);
        let stop_c = Arc::clone(&stop);
        let thread = thread::Builder::new()
            .name("hipparchia-agent-mcp".into())
            .spawn(move || accept_loop(&listener, &shared_c, &stop_c))?;

        Ok(Self {
            addr,
            shared,
            stop,
            thread: Some(thread),
        })
    }

    /// Full MCP endpoint URL (`http://127.0.0.1:<port>/mcp`).
    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}{MCP_PATH}", self.addr.port())
    }

    /// Bound loopback address.
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Per-turn bearer token (only ever passed to the agent launch; never logged).
    pub fn token(&self) -> &str {
        &self.shared.token
    }

    /// Launch details handed to the CLI backend.
    pub fn launch(&self) -> AgentLaunch {
        AgentLaunch::new(self.url(), self.shared.token.clone())
    }

    /// Number of `tools/call` requests served so far.
    pub fn tool_call_count(&self) -> usize {
        self.shared.tool_calls.load(Ordering::Relaxed)
    }

    /// Copy of the currently staged edit, if any.
    pub fn staged_edit(&self) -> Option<StagedEdit> {
        self.shared
            .staged
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns `true` once the listener has been closed.
    pub fn is_stopped(&self) -> bool {
        self.thread.is_none()
    }

    /// Closes the listener (no new connections) and returns the staged edit.
    pub fn stop(&mut self) -> Option<StagedEdit> {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        self.shared
            .staged
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }
}

impl Drop for McpServerHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn accept_loop(listener: &TcpListener, shared: &Arc<ServerShared>, stop: &AtomicBool) {
    while !stop.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, peer)) => {
                // Accepted sockets may inherit non-blocking mode from the listener.
                let _ = stream.set_nonblocking(false);
                if !is_loopback_peer(&peer) {
                    write_response(stream, &HttpResponse::text(403, "Forbidden"));
                    continue;
                }
                let active = shared.active_connections.fetch_add(1, Ordering::SeqCst);
                if active >= shared.limits.max_connections {
                    shared.active_connections.fetch_sub(1, Ordering::SeqCst);
                    write_response(stream, &HttpResponse::text(503, "Too many connections"));
                    continue;
                }
                let shared_c = Arc::clone(shared);
                let spawned = thread::Builder::new()
                    .name("hipparchia-agent-mcp-conn".into())
                    .spawn(move || {
                        handle_connection(&shared_c, stream, peer);
                        shared_c.active_connections.fetch_sub(1, Ordering::SeqCst);
                    });
                if spawned.is_err() {
                    shared.active_connections.fetch_sub(1, Ordering::SeqCst);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(_) => thread::sleep(Duration::from_millis(5)),
        }
    }
}

fn handle_connection(shared: &ServerShared, mut stream: TcpStream, peer: SocketAddr) {
    let _ = stream.set_read_timeout(Some(shared.limits.io_timeout));
    let _ = stream.set_write_timeout(Some(shared.limits.io_timeout));
    let response = {
        let mut reader = &stream;
        serve_request(shared, peer, &mut reader)
    };
    if let Some(resp) = response {
        let _ = stream.write_all(&resp.to_bytes());
        let _ = stream.flush();
    }
    linger_close(stream);
}

fn write_response(mut stream: TcpStream, resp: &HttpResponse) {
    let _ = stream.write_all(&resp.to_bytes());
    let _ = stream.flush();
    linger_close(stream);
}

/// Half-closes the socket and briefly drains unread input so the client receives the
/// full response instead of a connection reset.
fn linger_close(mut stream: TcpStream) {
    let _ = stream.shutdown(Shutdown::Write);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
    let mut sink = [0u8; 4096];
    let mut drained = 0usize;
    while drained < 64 * 1024 {
        match stream.read(&mut sink) {
            Ok(0) | Err(_) => break,
            Ok(n) => drained += n,
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal HTTP/1.1 handling (one request per connection, `Connection: close`)
// ---------------------------------------------------------------------------

/// HTTP response produced by the MCP server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
    pub extra_headers: Vec<(&'static str, String)>,
}

impl HttpResponse {
    fn text(status: u16, body: &str) -> Self {
        Self {
            status,
            content_type: "text/plain; charset=utf-8",
            body: body.as_bytes().to_vec(),
            extra_headers: Vec::new(),
        }
    }

    fn json(status: u16, value: &Value) -> Self {
        Self {
            status,
            content_type: "application/json",
            body: value.to_string().into_bytes(),
            extra_headers: Vec::new(),
        }
    }

    fn accepted() -> Self {
        Self {
            status: 202,
            content_type: "text/plain; charset=utf-8",
            body: Vec::new(),
            extra_headers: Vec::new(),
        }
    }

    /// Parses the body as JSON (test and diagnostics helper).
    pub fn json_body(&self) -> Option<Value> {
        serde_json::from_slice(&self.body).ok()
    }

    fn reason(&self) -> &'static str {
        match self.status {
            200 => "OK",
            202 => "Accepted",
            400 => "Bad Request",
            401 => "Unauthorized",
            403 => "Forbidden",
            404 => "Not Found",
            405 => "Method Not Allowed",
            411 => "Length Required",
            413 => "Payload Too Large",
            431 => "Request Header Fields Too Large",
            503 => "Service Unavailable",
            _ => "Error",
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut head = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n",
            self.status,
            self.reason(),
            self.content_type,
            self.body.len()
        );
        for (name, value) in &self.extra_headers {
            head.push_str(name);
            head.push_str(": ");
            head.push_str(value);
            head.push_str("\r\n");
        }
        head.push_str("\r\n");
        let mut out = head.into_bytes();
        out.extend_from_slice(&self.body);
        out
    }
}

struct HttpHead {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
}

impl HttpHead {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

enum HeadError {
    TooLarge,
    Malformed,
    Io,
}

fn read_http_head<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<HttpHead, HeadError> {
    let mut used = 0usize;
    let mut lines: Vec<String> = Vec::new();
    loop {
        let mut buf = Vec::new();
        let remaining = max_bytes.saturating_sub(used);
        if remaining == 0 {
            return Err(HeadError::TooLarge);
        }
        let n = reader
            .take(remaining as u64 + 1)
            .read_until(b'\n', &mut buf)
            .map_err(|_| HeadError::Io)?;
        if n == 0 {
            return Err(if lines.is_empty() {
                HeadError::Io
            } else {
                HeadError::Malformed
            });
        }
        used += n;
        if used > max_bytes || !buf.ends_with(b"\n") {
            return Err(if used > max_bytes {
                HeadError::TooLarge
            } else {
                HeadError::Malformed
            });
        }
        let line = String::from_utf8(buf).map_err(|_| HeadError::Malformed)?;
        let line = line.trim_end_matches(['\r', '\n']).to_string();
        if line.is_empty() {
            break;
        }
        lines.push(line);
    }

    let request_line = lines.first().ok_or(HeadError::Malformed)?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next().ok_or(HeadError::Malformed)?.to_string();
    let target = parts.next().ok_or(HeadError::Malformed)?;
    let path = target.split('?').next().unwrap_or(target).to_string();
    let mut headers = Vec::new();
    for line in &lines[1..] {
        let (k, v) = line.split_once(':').ok_or(HeadError::Malformed)?;
        headers.push((k.trim().to_string(), v.trim().to_string()));
    }
    Ok(HttpHead {
        method,
        path,
        headers,
    })
}

fn origin_is_local(origin: &str) -> bool {
    let lower = origin.trim().to_ascii_lowercase();
    let host_port = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"))
        .unwrap_or(&lower);
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

/// Reads and answers one HTTP request from `reader`. Returns `None` when the client
/// disconnected before sending a full request head.
///
/// Check order: loopback peer, path, bearer token, method, `Origin`, body size, JSON-RPC.
fn serve_request<R: Read>(
    shared: &ServerShared,
    peer: SocketAddr,
    reader: &mut R,
) -> Option<HttpResponse> {
    if !is_loopback_peer(&peer) {
        return Some(HttpResponse::text(403, "Forbidden"));
    }
    let mut buffered = BufReader::new(reader);
    let head = match read_http_head(&mut buffered, shared.limits.max_header_bytes) {
        Ok(h) => h,
        Err(HeadError::TooLarge) => {
            return Some(HttpResponse::text(431, "Request headers too large"))
        }
        Err(HeadError::Malformed) => return Some(HttpResponse::text(400, "Malformed request")),
        Err(HeadError::Io) => return None,
    };

    if head.path != MCP_PATH {
        return Some(HttpResponse::text(404, "Not found"));
    }

    let authorized = head
        .header("authorization")
        .and_then(|v| {
            let (scheme, value) = v.split_once(' ')?;
            scheme
                .eq_ignore_ascii_case("bearer")
                .then_some(value.trim())
        })
        .is_some_and(|tok| constant_time_eq(tok.as_bytes(), shared.token.as_bytes()));
    if !authorized {
        let mut resp = HttpResponse::text(401, "Unauthorized");
        resp.extra_headers
            .push(("WWW-Authenticate", "Bearer".to_string()));
        return Some(resp);
    }

    if !head.method.eq_ignore_ascii_case("POST") {
        let mut resp = HttpResponse::text(405, "Only POST is supported");
        resp.extra_headers.push(("Allow", "POST".to_string()));
        return Some(resp);
    }

    if let Some(origin) = head.header("origin") {
        if !origin_is_local(origin) {
            return Some(HttpResponse::text(403, "Forbidden origin"));
        }
    }

    if head
        .header("transfer-encoding")
        .is_some_and(|v| !v.eq_ignore_ascii_case("identity"))
    {
        return Some(HttpResponse::text(411, "Content-Length required"));
    }
    let Some(len) = head
        .header("content-length")
        .and_then(|v| v.parse::<usize>().ok())
    else {
        return Some(HttpResponse::text(411, "Content-Length required"));
    };
    if len > shared.limits.max_body_bytes {
        return Some(HttpResponse::text(413, "Request body too large"));
    }

    let mut body = vec![0u8; len];
    if buffered.read_exact(&mut body).is_err() {
        return Some(HttpResponse::text(400, "Incomplete request body"));
    }
    Some(handle_rpc_body(shared, &body))
}

// ---------------------------------------------------------------------------
// JSON-RPC 2.0 / MCP dispatch
// ---------------------------------------------------------------------------

fn rpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

fn rpc_result(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn handle_rpc_body(shared: &ServerShared, body: &[u8]) -> HttpResponse {
    let Ok(value) = serde_json::from_slice::<Value>(body) else {
        return HttpResponse::json(400, &rpc_error(Value::Null, -32700, "Parse error"));
    };
    match value {
        Value::Array(items) => {
            if items.is_empty() {
                return HttpResponse::json(
                    400,
                    &rpc_error(Value::Null, -32600, "Empty batch is not allowed"),
                );
            }
            let responses: Vec<Value> = items
                .iter()
                .filter_map(|m| handle_message(shared, m))
                .collect();
            if responses.is_empty() {
                HttpResponse::accepted()
            } else {
                HttpResponse::json(200, &Value::Array(responses))
            }
        }
        Value::Object(_) => match handle_message(shared, &value) {
            Some(resp) => HttpResponse::json(200, &resp),
            None => HttpResponse::accepted(),
        },
        _ => HttpResponse::json(400, &rpc_error(Value::Null, -32600, "Invalid request")),
    }
}

fn handle_message(shared: &ServerShared, msg: &Value) -> Option<Value> {
    let method = msg.get("method").and_then(Value::as_str)?;
    // Notifications (no id) never get a response.
    let id = msg.get("id").cloned().filter(|v| !v.is_null())?;
    let params = msg.get("params").cloned().unwrap_or(Value::Null);
    let response = match method {
        "initialize" => {
            let requested = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or("");
            let version = SUPPORTED_PROTOCOL_VERSIONS
                .iter()
                .find(|v| **v == requested)
                .copied()
                .unwrap_or(SUPPORTED_PROTOCOL_VERSIONS[0]);
            rpc_result(
                id,
                json!({
                    "protocolVersion": version,
                    "capabilities": { "tools": { "listChanged": false } },
                    "serverInfo": { "name": MCP_SERVER_NAME, "version": env!("CARGO_PKG_VERSION") },
                    "instructions": "Hipparchia sketch tools. Read the sketch, check docs, compile candidates and propose one full new sketch for the user to review. Nothing you propose is applied until the user clicks [APPLY]."
                }),
            )
        }
        "ping" => rpc_result(id, json!({})),
        "tools/list" => rpc_result(id, json!({ "tools": tool_definitions() })),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match call_tool(shared, name, &args) {
                Some(result) => rpc_result(id, result),
                None => rpc_error(id, -32602, &format!("Unknown tool: {name}")),
            }
        }
        _ => rpc_error(id, -32601, &format!("Method not found: {method}")),
    };
    Some(response)
}

/// MCP `tools/list` definitions for the five Hipparchia tools.
pub fn tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "read_sketch",
            "description": "Returns the sketch currently open in the Hipparchia editor (including unsaved changes), with line numbers, plus its title.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        }),
        json!({
            "name": "list_diagnostics",
            "description": "Returns the current Rust compiler (rustc) and WGSL shader diagnostics for the open sketch.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        }),
        json!({
            "name": "lookup_hipparchia_docs",
            "description": "Searches the Hipparchia API card and reference pages. Use it before using a function you are not sure about.",
            "inputSchema": {
                "type": "object",
                "properties": { "query": { "type": "string", "description": "Function names, error text or a short question." } },
                "required": ["query"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "compile_sketch",
            "description": "Compiles a complete candidate sketch with Hipparchia's own Rust toolchain and WGSL validator. Does not change the user's sketch.",
            "inputSchema": {
                "type": "object",
                "properties": { "candidate_source": { "type": "string", "description": "The full sketch source to compile." } },
                "required": ["candidate_source"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "propose_sketch_edit",
            "description": "Stages a complete new version of the sketch for the user to review as a diff. It is compiled first; if it does not build, fix the errors and call again. The user decides whether to apply it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "new_source": { "type": "string", "description": "The full new sketch source." },
                    "summary": { "type": "string", "description": "One plain sentence describing the change." }
                },
                "required": ["new_source", "summary"],
                "additionalProperties": false
            }
        }),
    ]
}

fn tool_result(text: String, structured: Value, is_error: bool) -> Value {
    json!({
        "content": [ { "type": "text", "text": text } ],
        "structuredContent": structured,
        "isError": is_error
    })
}

fn diagnostic_json(d: &CompilerDiagnostic) -> Value {
    json!({
        "severity": d.severity.label(),
        "code": d.code,
        "line": d.line_start,
        "column": d.column_start,
        "message": d.message,
        "label": d.label,
    })
}

fn diagnostics_text(diags: &[CompilerDiagnostic]) -> String {
    let mut out = String::new();
    for d in diags.iter().take(MAX_DIAGNOSTICS_IN_RESULT) {
        out.push_str(&format!(
            "- {} line {}:{}: {}",
            d.severity.label(),
            d.line_start,
            d.column_start,
            d.display_headline()
        ));
        if let Some(label) = d.label.as_deref().filter(|l| !l.is_empty()) {
            out.push_str(&format!(" ({label})"));
        }
        out.push('\n');
    }
    if diags.len() > MAX_DIAGNOSTICS_IN_RESULT {
        out.push_str(&format!(
            "(+{} more)\n",
            diags.len() - MAX_DIAGNOSTICS_IN_RESULT
        ));
    }
    out
}

fn check_json(check: &CandidateCheck) -> Value {
    json!({
        "builds": check.builds,
        "error_count": check.error_count(),
        "summary": check.summary,
        "diagnostics": check
            .diagnostics
            .iter()
            .take(MAX_DIAGNOSTICS_IN_RESULT)
            .map(diagnostic_json)
            .collect::<Vec<_>>(),
    })
}

fn check_text(check: &CandidateCheck) -> String {
    if check.builds {
        "It builds: rustc and the WGSL validator accept it.".to_string()
    } else if check.diagnostics.is_empty() {
        format!("It does not build: {}", check.summary)
    } else {
        format!(
            "It does not build:\n{}",
            diagnostics_text(&check.diagnostics)
        )
    }
}

/// Executes one tool call. Returns `None` for an unknown tool name.
fn call_tool(shared: &ServerShared, name: &str, args: &Value) -> Option<Value> {
    if !AGENT_TOOL_NAMES.contains(&name) {
        return None;
    }
    let call_no = shared.tool_calls.fetch_add(1, Ordering::SeqCst) + 1;
    if call_no > shared.limits.max_tool_calls {
        if !shared.limit_reported.swap(true, Ordering::SeqCst) {
            (shared.on_activity)(AgentToolActivity::CallLimitReached {
                limit: shared.limits.max_tool_calls,
            });
        }
        let limit = shared.limits.max_tool_calls;
        return Some(tool_result(
            format!("Tool call limit for this turn ({limit}) reached. Stop calling tools and explain what you did."),
            json!({ "limit_reached": true, "limit": limit }),
            true,
        ));
    }

    let toolbox = &shared.toolbox;
    let result = match name {
        "read_sketch" => {
            (shared.on_activity)(AgentToolActivity::ReadSketch);
            tool_read_sketch(toolbox)
        }
        "list_diagnostics" => {
            (shared.on_activity)(AgentToolActivity::ListedDiagnostics {
                count: toolbox.diagnostics.len(),
            });
            tool_list_diagnostics(toolbox)
        }
        "lookup_hipparchia_docs" => {
            let query = args
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if query.is_empty() {
                return Some(invalid_args("`query` must be a non-empty string."));
            }
            (shared.on_activity)(AgentToolActivity::CheckedDocs {
                query: query.to_string(),
            });
            tool_lookup_docs(query)
        }
        "compile_sketch" => {
            let Some(source) = candidate_arg(args, "candidate_source") else {
                return Some(invalid_args(&format!(
                    "`candidate_source` must be a non-empty string of at most {MAX_CANDIDATE_BYTES} bytes."
                )));
            };
            let check = run_compile(shared, source);
            (shared.on_activity)(AgentToolActivity::Compiled {
                builds: check.builds,
                errors: check.error_count(),
            });
            tool_result(check_text(&check), check_json(&check), false)
        }
        "propose_sketch_edit" => {
            let Some(source) = candidate_arg(args, "new_source") else {
                return Some(invalid_args(&format!(
                    "`new_source` must be a non-empty string of at most {MAX_CANDIDATE_BYTES} bytes."
                )));
            };
            let summary = args
                .get("summary")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .chars()
                .take(400)
                .collect::<String>();
            let check = run_compile(shared, source);
            let builds = check.builds;
            let errors = check.error_count();
            let mut structured = check_json(&check);
            let text = if builds {
                format!(
                    "Staged for review. {}\nThe user will see a diff and decide whether to click [APPLY]. Now explain the change in 1-3 plain sentences.",
                    check_text(&check)
                )
            } else {
                format!(
                    "Staged, but it cannot be applied until it builds. {}\nFix the errors and call propose_sketch_edit again with the full corrected source.",
                    check_text(&check)
                )
            };
            *shared.staged.lock().unwrap_or_else(|e| e.into_inner()) = Some(StagedEdit {
                source: source.to_string(),
                summary,
                check,
            });
            if let Some(obj) = structured.as_object_mut() {
                obj.insert("staged".to_string(), Value::Bool(true));
            }
            (shared.on_activity)(AgentToolActivity::ProposedEdit { builds, errors });
            tool_result(text, structured, false)
        }
        _ => return None,
    };
    Some(result)
}

fn invalid_args(message: &str) -> Value {
    tool_result(
        format!("Invalid arguments: {message}"),
        json!({ "invalid_arguments": message }),
        true,
    )
}

fn candidate_arg<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty() && s.len() <= MAX_CANDIDATE_BYTES)
}

fn run_compile(shared: &ServerShared, source: &str) -> CandidateCheck {
    // The toolchain shares one verify directory, so compile one candidate at a time.
    let _guard = shared
        .compile_lock
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    (shared.toolbox.compiler)(source)
}

fn tool_read_sketch(toolbox: &AgentToolbox) -> Value {
    let lines: Vec<&str> = toolbox.sketch_source.lines().collect();
    let width = lines.len().max(1).to_string().len();
    let mut text = format!("Sketch: {}", toolbox.sketch_title);
    if toolbox.unsaved {
        text.push_str(" (unsaved changes)");
    }
    if toolbox.read_only_example {
        text.push_str(" (read-only example; the user must duplicate it before applying edits)");
    }
    text.push_str(&format!("\nLines: {}\n\n", lines.len()));
    for (i, line) in lines.iter().enumerate() {
        text.push_str(&format!("{:>width$} | {line}\n", i + 1));
    }
    tool_result(
        text,
        json!({
            "title": toolbox.sketch_title,
            "line_count": lines.len(),
            "unsaved": toolbox.unsaved,
            "read_only_example": toolbox.read_only_example,
        }),
        false,
    )
}

fn tool_list_diagnostics(toolbox: &AgentToolbox) -> Value {
    let text = if toolbox.diagnostics.is_empty() {
        "No compiler or shader problems: the sketch builds.".to_string()
    } else {
        format!(
            "{} problem(s):\n{}",
            toolbox.diagnostics.len(),
            diagnostics_text(&toolbox.diagnostics)
        )
    };
    tool_result(
        text,
        json!({
            "count": toolbox.diagnostics.len(),
            "diagnostics": toolbox
                .diagnostics
                .iter()
                .take(MAX_DIAGNOSTICS_IN_RESULT)
                .map(diagnostic_json)
                .collect::<Vec<_>>(),
        }),
        false,
    )
}

fn tool_lookup_docs(query: &str) -> Value {
    let lookup = lookup_hipparchia_docs(query);
    tool_result(
        lookup.to_text(),
        json!({
            "query": query,
            "pages": lookup
                .docs
                .iter()
                .map(|d| json!({ "title": d.title, "url": d.url }))
                .collect::<Vec<_>>(),
        }),
        false,
    )
}

// ---------------------------------------------------------------------------
// Agent turn runner
// ---------------------------------------------------------------------------

/// Result of a finished agent edit turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentTurnOutcome {
    /// The agent's plain-language explanation (streamed text).
    pub explanation: String,
    /// The last edit it proposed, if any (built or not).
    pub staged: Option<StagedEdit>,
    /// Number of tool calls it made.
    pub tool_calls: usize,
}

/// Runs one agent edit turn: starts the MCP server, runs the CLI agent with only that
/// server as its tools, then stops the server (on success, error, cancel, or timeout).
///
/// The staged edit is returned only on success; on cancel or failure it is discarded.
pub fn run_agent_edit_turn(
    backend: &dyn CliAgentBackend,
    req: &CliTurnRequest<'_>,
    toolbox: AgentToolbox,
    limits: McpLimits,
    cancel_flag: &Arc<AtomicBool>,
    on_delta: &mut dyn FnMut(&str),
    on_activity: ActivitySink,
) -> Result<AgentTurnOutcome, CliAgentError> {
    if !backend.supports_agent_mode() {
        return Err(CliAgentError::ProtocolError {
            tool: backend.tool(),
            detail: format!(
                "{} cannot run in agent mode (it stays chat-only).",
                backend.tool().display_name()
            ),
        });
    }
    let mut server = McpServerHandle::start(toolbox, limits, on_activity).map_err(|e| {
        CliAgentError::ProcessFailed {
            tool: backend.tool(),
            exit_summary: "could not start Hipparchia tool server".to_string(),
            stderr_tail: String::new(),
            detail: e.to_string(),
        }
    })?;
    let launch = server.launch();
    let agent_req = CliTurnRequest {
        binary: req.binary,
        model: req.model,
        prompt: req.prompt,
        conversation_key: req.conversation_key,
        timeouts: req.timeouts,
        extra_path: req.extra_path,
        agent: Some(&launch),
    };
    let result = backend.run_turn(&agent_req, cancel_flag, on_delta);
    let tool_calls = server.tool_call_count();
    let staged = server.stop();
    drop(server);

    match result {
        Ok(explanation) => Ok(AgentTurnOutcome {
            explanation,
            staged,
            tool_calls,
        }),
        Err(CliAgentError::ProtocolError { .. }) if staged.is_some() => Ok(AgentTurnOutcome {
            explanation: String::new(),
            staged,
            tool_calls,
        }),
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::DiagnosticSeverity;
    use std::net::{Ipv6Addr, SocketAddrV4, SocketAddrV6};

    fn diag(line: usize, message: &str) -> CompilerDiagnostic {
        CompilerDiagnostic {
            severity: DiagnosticSeverity::Error,
            code: Some("E0308".to_string()),
            message: message.to_string(),
            label: Some("expected `f32`".to_string()),
            notes: Vec::new(),
            line_start: line,
            line_end: line,
            column_start: 12,
            column_end: 14,
            rendered: String::new(),
        }
    }

    /// Stub compiler: builds unless the candidate contains `BROKEN`.
    fn stub_compiler(calls: Arc<AtomicUsize>) -> CandidateCompiler {
        Arc::new(move |src: &str| {
            calls.fetch_add(1, Ordering::SeqCst);
            if src.contains("BROKEN") {
                CandidateCheck {
                    builds: false,
                    diagnostics: vec![diag(2, "mismatched types")],
                    summary: "build failed".to_string(),
                }
            } else {
                CandidateCheck::ok()
            }
        })
    }

    const SKETCH: &str =
        "use hipparchia::prelude::*;\nfn draw() { circle(64, 64.0, 40.0); }\nsketch!(fn draw);\n";

    fn toolbox(calls: Arc<AtomicUsize>) -> AgentToolbox {
        AgentToolbox {
            sketch_title: "waves".to_string(),
            sketch_source: SKETCH.to_string(),
            unsaved: true,
            read_only_example: false,
            diagnostics: vec![diag(2, "mismatched types")],
            compiler: stub_compiler(calls),
        }
    }

    fn start_server(limits: McpLimits) -> (McpServerHandle, Arc<Mutex<Vec<AgentToolActivity>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let log_c = Arc::clone(&log);
        let server = McpServerHandle::start(
            toolbox(Arc::new(AtomicUsize::new(0))),
            limits,
            Box::new(move |a| log_c.lock().unwrap().push(a)),
        )
        .expect("start server");
        (server, log)
    }

    /// Minimal stub MCP client: one raw HTTP request per connection.
    fn raw_http(addr: SocketAddr, request: &[u8]) -> (u16, String) {
        let mut stream = TcpStream::connect(addr).expect("connect");
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        stream.write_all(request).expect("write request");
        let mut out = Vec::new();
        let _ = stream.read_to_end(&mut out);
        let text = String::from_utf8_lossy(&out).into_owned();
        let status = text
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let body = text
            .split_once("\r\n\r\n")
            .map(|(_, b)| b.to_string())
            .unwrap_or_default();
        (status, body)
    }

    fn post(addr: SocketAddr, token: Option<&str>, body: &str) -> (u16, String) {
        let auth = token
            .map(|t| format!("Authorization: Bearer {t}\r\n"))
            .unwrap_or_default();
        let req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\n{auth}Content-Length: {}\r\n\r\n{body}",
            body.len()
        );
        raw_http(addr, req.as_bytes())
    }

    fn rpc(server: &McpServerHandle, id: u64, method: &str, params: Value) -> Value {
        let body = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        let (status, text) = post(server.local_addr(), Some(server.token()), &body.to_string());
        assert_eq!(status, 200, "unexpected status for {method}: {text}");
        serde_json::from_str(&text).expect("json response")
    }

    fn call(server: &McpServerHandle, id: u64, name: &str, args: Value) -> Value {
        rpc(
            server,
            id,
            "tools/call",
            json!({ "name": name, "arguments": args }),
        )["result"]
            .clone()
    }

    #[test]
    fn rejects_missing_or_wrong_token_and_wrong_path_or_method() {
        let (server, log) = start_server(McpLimits::default());
        let init = json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}).to_string();

        assert_eq!(post(server.local_addr(), None, &init).0, 401);
        assert_eq!(
            post(server.local_addr(), Some("not-the-token"), &init).0,
            401
        );
        let lower_case_scheme = format!(
            "POST /mcp HTTP/1.1\r\nauthorization: bearer {}x\r\nContent-Length: {}\r\n\r\n{init}",
            server.token(),
            init.len()
        );
        assert_eq!(
            raw_http(server.local_addr(), lower_case_scheme.as_bytes()).0,
            401
        );

        let wrong_path = format!(
            "POST /other HTTP/1.1\r\nAuthorization: Bearer {}\r\nContent-Length: 2\r\n\r\n{{}}",
            server.token()
        );
        assert_eq!(raw_http(server.local_addr(), wrong_path.as_bytes()).0, 404);

        let get = format!(
            "GET /mcp HTTP/1.1\r\nAuthorization: Bearer {}\r\n\r\n",
            server.token()
        );
        assert_eq!(raw_http(server.local_addr(), get.as_bytes()).0, 405);

        let foreign_origin = format!(
            "POST /mcp HTTP/1.1\r\nAuthorization: Bearer {}\r\nOrigin: https://evil.example\r\nContent-Length: {}\r\n\r\n{init}",
            server.token(),
            init.len()
        );
        assert_eq!(
            raw_http(server.local_addr(), foreign_origin.as_bytes()).0,
            403
        );

        // A valid token still works, and nothing above ran a tool.
        assert_eq!(
            post(server.local_addr(), Some(server.token()), &init).0,
            200
        );
        assert!(log.lock().unwrap().is_empty());
        assert_eq!(server.tool_call_count(), 0);
    }

    #[test]
    fn rejects_non_loopback_peers() {
        assert!(is_loopback_peer(&SocketAddr::V4(SocketAddrV4::new(
            Ipv4Addr::LOCALHOST,
            1
        ))));
        assert!(is_loopback_peer(&SocketAddr::V6(SocketAddrV6::new(
            Ipv6Addr::LOCALHOST,
            1,
            0,
            0
        ))));
        let lan = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(192, 168, 1, 20), 5555));
        assert!(!is_loopback_peer(&lan));
        let mapped_lan = SocketAddr::V6(SocketAddrV6::new(
            Ipv4Addr::new(10, 0, 0, 2).to_ipv6_mapped(),
            1,
            0,
            0,
        ));
        assert!(!is_loopback_peer(&mapped_lan));

        // Even with the right token, a non-loopback peer is refused before parsing.
        let (server, _log) = start_server(McpLimits::default());
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}).to_string();
        let raw = format!(
            "POST /mcp HTTP/1.1\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            server.token(),
            body.len()
        );
        let mut cursor = io::Cursor::new(raw.into_bytes());
        let resp = serve_request(&server.shared, lan, &mut cursor).expect("response");
        assert_eq!(resp.status, 403);
        let mut cursor = io::Cursor::new(Vec::<u8>::new());
        let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 9));
        assert!(serve_request(&server.shared, loopback, &mut cursor).is_none());
    }

    #[test]
    fn enforces_body_header_and_tool_call_limits() {
        let limits = McpLimits {
            max_body_bytes: 512,
            max_header_bytes: 400,
            max_tool_calls: 2,
            ..McpLimits::default()
        };
        let (server, log) = start_server(limits);

        // Oversized body is refused from Content-Length alone (413).
        let big = format!(
            "POST /mcp HTTP/1.1\r\nAuthorization: Bearer {}\r\nContent-Length: 4096\r\n\r\n",
            server.token()
        );
        assert_eq!(raw_http(server.local_addr(), big.as_bytes()).0, 413);

        // Oversized headers (431).
        let huge_header = format!("POST /mcp HTTP/1.1\r\nX-Pad: {}\r\n\r\n", "a".repeat(600));
        assert_eq!(raw_http(server.local_addr(), huge_header.as_bytes()).0, 431);

        // Missing Content-Length (411).
        let no_len = format!(
            "POST /mcp HTTP/1.1\r\nAuthorization: Bearer {}\r\nTransfer-Encoding: chunked\r\n\r\n",
            server.token()
        );
        assert_eq!(raw_http(server.local_addr(), no_len.as_bytes()).0, 411);

        // Two calls allowed, the third is refused with isError and a single activity line.
        assert_eq!(call(&server, 1, "read_sketch", json!({}))["isError"], false);
        assert_eq!(
            call(&server, 2, "list_diagnostics", json!({}))["isError"],
            false
        );
        let third = call(&server, 3, "read_sketch", json!({}));
        assert_eq!(third["isError"], true);
        assert_eq!(third["structuredContent"]["limit_reached"], true);
        let fourth = call(&server, 4, "read_sketch", json!({}));
        assert_eq!(fourth["isError"], true);
        let entries = log.lock().unwrap().clone();
        assert_eq!(
            entries
                .iter()
                .filter(|a| matches!(a, AgentToolActivity::CallLimitReached { limit: 2 }))
                .count(),
            1
        );
        assert_eq!(entries.len(), 3);
    }

    #[test]
    fn initialize_list_and_each_tool_result_shape() {
        let calls = Arc::new(AtomicUsize::new(0));
        let log = Arc::new(Mutex::new(Vec::new()));
        let log_c = Arc::clone(&log);
        let server = McpServerHandle::start(
            toolbox(Arc::clone(&calls)),
            McpLimits::default(),
            Box::new(move |a| log_c.lock().unwrap().push(a)),
        )
        .unwrap();
        assert!(server.url().starts_with("http://127.0.0.1:"));
        assert!(server.url().ends_with("/mcp"));
        assert_eq!(server.token().len(), 64);
        assert!(!format!("{server:?}").contains(server.token()));

        let init = rpc(
            &server,
            1,
            "initialize",
            json!({"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"stub","version":"0"}}),
        );
        assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(init["result"]["serverInfo"]["name"], "hipparchia");
        assert!(init["result"]["capabilities"]["tools"].is_object());

        // Notifications get 202 with no body.
        let note = json!({"jsonrpc":"2.0","method":"notifications/initialized"}).to_string();
        assert_eq!(
            post(server.local_addr(), Some(server.token()), &note).0,
            202
        );

        let list = rpc(&server, 2, "tools/list", json!({}));
        let names: Vec<&str> = list["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, AGENT_TOOL_NAMES.to_vec());
        for tool in list["result"]["tools"].as_array().unwrap() {
            assert_eq!(tool["inputSchema"]["type"], "object");
        }

        let read = call(&server, 3, "read_sketch", json!({}));
        let read_text = read["content"][0]["text"].as_str().unwrap();
        assert!(read_text.starts_with("Sketch: waves (unsaved changes)"));
        assert!(read_text.contains("2 | fn draw() { circle(64, 64.0, 40.0); }"));
        assert_eq!(read["structuredContent"]["line_count"], 3);
        assert_eq!(read["structuredContent"]["title"], "waves");

        let diags = call(&server, 4, "list_diagnostics", json!({}));
        assert_eq!(diags["structuredContent"]["count"], 1);
        assert_eq!(diags["structuredContent"]["diagnostics"][0]["line"], 2);
        assert_eq!(
            diags["structuredContent"]["diagnostics"][0]["severity"],
            "error"
        );

        let docs = call(
            &server,
            5,
            "lookup_hipparchia_docs",
            json!({"query": "circle"}),
        );
        let docs_text = docs["content"][0]["text"].as_str().unwrap();
        assert!(docs_text.contains("Hipparchia API Card"));
        assert!(docs["structuredContent"]["pages"].as_array().is_some());
        let bad_docs = call(&server, 6, "lookup_hipparchia_docs", json!({}));
        assert_eq!(bad_docs["isError"], true);

        let ok = call(
            &server,
            7,
            "compile_sketch",
            json!({"candidate_source": SKETCH.replace("64,", "64.0,")}),
        );
        assert_eq!(ok["structuredContent"]["builds"], true);
        let bad = call(
            &server,
            8,
            "compile_sketch",
            json!({"candidate_source": "BROKEN"}),
        );
        assert_eq!(bad["structuredContent"]["builds"], false);
        assert_eq!(bad["structuredContent"]["error_count"], 1);
        assert!(bad["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("line 2:12"));
        // compile_sketch never stages anything.
        assert!(server.staged_edit().is_none());

        let proposed = call(
            &server,
            9,
            "propose_sketch_edit",
            json!({"new_source": SKETCH.replace("64,", "64.0,"), "summary": "Use a decimal"}),
        );
        assert_eq!(proposed["structuredContent"]["staged"], true);
        assert_eq!(proposed["structuredContent"]["builds"], true);
        let staged = server.staged_edit().expect("staged");
        assert!(staged.check.builds);
        assert_eq!(staged.summary, "Use a decimal");

        let unknown = rpc(
            &server,
            10,
            "tools/call",
            json!({"name": "run_shell", "arguments": {}}),
        );
        assert_eq!(unknown["error"]["code"], -32602);
        let missing = rpc(&server, 11, "resources/list", json!({}));
        assert_eq!(missing["error"]["code"], -32601);

        assert_eq!(calls.load(Ordering::SeqCst), 3);
        let lines: Vec<String> = log.lock().unwrap().iter().map(|a| a.line()).collect();
        assert_eq!(
            lines,
            vec![
                "read the sketch",
                "checked problems: 1",
                "checked docs: circle",
                "compiled: builds",
                "compiled: 1 error",
                "proposed edit: builds",
            ]
        );
    }

    #[test]
    fn staging_keeps_last_proposal_and_never_touches_the_snapshot() {
        let (mut server, _log) = start_server(McpLimits::default());
        let snapshot_before = server.shared.toolbox.sketch_source.clone();
        call(
            &server,
            1,
            "propose_sketch_edit",
            json!({"new_source": "BROKEN v1", "summary": "first"}),
        );
        let failing = server.staged_edit().unwrap();
        assert!(!failing.check.builds);
        call(
            &server,
            2,
            "propose_sketch_edit",
            json!({"new_source": "fixed v2", "summary": "second"}),
        );
        assert_eq!(server.shared.toolbox.sketch_source, snapshot_before);
        let read = call(&server, 3, "read_sketch", json!({}));
        assert!(!read["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("fixed v2"));
        let staged = server.stop().expect("staged edit returned on stop");
        assert_eq!(staged.source, "fixed v2");
        assert!(staged.check.builds);
        assert!(server.is_stopped());
    }

    #[test]
    fn stop_closes_the_listener() {
        let (mut server, _log) = start_server(McpLimits::default());
        let addr = server.local_addr();
        assert!(TcpStream::connect(addr).is_ok());
        server.stop();
        drop(server);
        thread::sleep(Duration::from_millis(50));
        assert!(
            TcpStream::connect_timeout(&addr, Duration::from_millis(500)).is_err(),
            "listener must be closed after stop"
        );
    }

    #[test]
    fn origin_check_accepts_only_loopback_names() {
        assert!(origin_is_local("http://127.0.0.1:4000"));
        assert!(origin_is_local("http://localhost"));
        assert!(origin_is_local("http://[::1]:9"));
        assert!(!origin_is_local("https://example.com"));
        assert!(!origin_is_local("http://127.0.0.1.evil.com"));
    }
}
