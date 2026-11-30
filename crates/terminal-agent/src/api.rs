use crate::auth;
use anyhow::{Context, Result};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fmt;
use std::io::{BufRead, BufReader};
use std::time::Duration;

/// Appended to "cannot reach the server" errors.
pub const BACKEND_HINT: &str =
    "is the CodeAgents backend running? (codeagents serve / open the app)";

#[derive(Debug, Clone)]
pub struct ApiClient {
    base_url: String,
    client: Client,
    /// No short overall timeout: NDJSON streams stay open for a whole run.
    stream_client: Client,
}

/// Non-2xx answer from the backend.
#[derive(Debug, Clone)]
pub struct HttpError {
    pub status: u16,
    pub body: String,
}

impl fmt::Display for HttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "server returned {}: {}", self.status, self.body.trim())
    }
}

impl std::error::Error for HttpError {}

impl HttpError {
    /// The `error` field of a JSON error body (`{"error": "busy"}`).
    pub fn code(&self) -> Option<String> {
        serde_json::from_str::<Value>(&self.body)
            .ok()?
            .get("error")?
            .as_str()
            .map(str::to_string)
    }

    /// 404 for an unknown *route* — an older server without the Sessions API
    /// v2 — as opposed to an unknown chat or project id.
    pub fn is_missing_route(&self) -> bool {
        self.status == 404
            && !matches!(
                self.code().as_deref(),
                Some("chat_not_found" | "project_not_found")
            )
    }

    pub fn is_busy(&self) -> bool {
        self.status == 409
    }
}

fn http_error(err: &anyhow::Error) -> Option<&HttpError> {
    err.downcast_ref::<HttpError>()
}

/// True when `err` means "this server predates the v2 endpoints".
pub fn is_missing_route(err: &anyhow::Error) -> bool {
    http_error(err).is_some_and(HttpError::is_missing_route)
}

/// True when `err` is `409 {"error": "busy"}` (a run is already active).
pub fn is_busy(err: &anyhow::Error) -> bool {
    http_error(err).is_some_and(HttpError::is_busy)
}

#[derive(Debug, Deserialize)]
pub struct HealthResponse {
    pub ok: bool,
}

#[derive(Debug, Deserialize)]
pub struct ChatResponse {
    pub answer: String,
    #[allow(dead_code)]
    pub chat_id: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ToolResponse {
    pub tool: String,
    pub confirmation_required: bool,
    pub result: Value,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ConfigModel {
    pub key: String,
    pub name: String,
    pub role: String,
    #[serde(default)]
    pub context_tokens: Option<u64>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ModelsResponse {
    pub models: Vec<ConfigModel>,
}

/// Row from `GET /inference/models` (registry + discovered Ollama models).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct InferenceModelEntry {
    pub key: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub profile: String,
    #[serde(default)]
    pub runtime_model: String,
    #[serde(default)]
    pub notes: String,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct InferenceModelsResponse {
    pub models: Vec<InferenceModelEntry>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolInfo {
    pub name: String,
    pub kind: String,
    pub permission: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub description: String,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ToolsResponse {
    pub tools: Vec<ToolInfo>,
}

#[derive(Debug, Serialize)]
pub struct ChatPayload<'a> {
    pub prompt: &'a str,
    pub task: &'a str,
    pub workspace: &'a str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ContentBlock {
    #[serde(rename = "type")]
    pub content_type: String,
    pub text: String,
}

impl<'de> serde::Deserialize<'de> for ContentBlock {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw: Value = Value::deserialize(deserializer)?;
        let content_type = raw
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("text")
            .to_string();
        let text = raw
            .get("text")
            .or_else(|| raw.get("thinking"))
            .or_else(|| raw.get("function"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| {
                if let Some(fc) = raw.get("function_call") {
                    serde_json::to_string(fc).unwrap_or_default()
                } else {
                    String::new()
                }
            });
        Ok(ContentBlock { content_type, text })
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub index: usize,
    pub content: Vec<ContentBlock>,
}

#[derive(Debug, Serialize)]
pub struct StructuredChat {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub meta: Value,
}

#[derive(Debug, Deserialize)]
pub struct ChatsResponse {
    pub chats: Vec<Value>,
}

#[derive(Debug, Deserialize)]
pub struct ChatEnvelope {
    pub chat: StoredChat,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StoredChat {
    pub id: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub meta: Value,
}

#[derive(Debug, Serialize)]
pub struct StructuredChatPayload<'a> {
    pub chat: StructuredChat,
    pub task: &'a str,
    pub workspace: &'a str,
}

// ─── Sessions API v2 (docs/api-sessions-v2.md) ──────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct Project {
    pub id: String,
    #[serde(default)]
    #[allow(dead_code)]
    pub root: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatSummary {
    pub id: String,
    #[serde(default)]
    pub title: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RunAccepted {
    #[allow(dead_code)]
    pub run_id: String,
    #[allow(dead_code)]
    pub chat_id: String,
}

/// A chat created for a new conversation.
#[derive(Debug, Clone)]
pub struct NewChat {
    pub id: String,
    pub title: String,
    /// Created through the v2 endpoints (false: legacy `POST /chats`).
    pub v2: bool,
}

/// Body of `POST /chats/{id}/messages`.
pub fn message_body(text: &str, mode: Option<&str>, model: Option<&str>) -> Value {
    let mut body = json!({ "text": text });
    if let Some(mode) = mode.filter(|m| !m.is_empty()) {
        body["mode"] = json!(mode);
    }
    if let Some(model) = model.filter(|m| !m.is_empty()) {
        body["model"] = json!(model);
    }
    body
}

/// Path of `GET /chats/{id}/events?after=<seq>`.
pub fn events_path(chat_id: &str, after: u64) -> String {
    format!("/chats/{chat_id}/events?after={after}")
}

/// Unread inbox mail delivered at the start of a run (`run_start.inbox`).
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct InboxItem {
    #[serde(default)]
    pub from_chat_id: Option<String>,
    #[serde(default)]
    pub from_title: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    Delta {
        content: String,
    },
    Thinking {
        content: String,
    },
    ToolCall {
        name: String,
        arguments: String,
    },
    ToolCallStart {
        index: u32,
        name: String,
    },
    ToolCallDelta {
        index: u32,
        name: String,
        delta: String,
    },
    ToolResult {
        name: String,
        result: String,
    },
    ToolPending {
        decision_id: String,
        name: String,
        arguments: String,
        remember_supported: bool,
        /// A broader "remember" the server offers (`python3 -m pytest *`).
        remember_pattern: Option<String>,
        warning: String,
    },
    ModelInfo {
        model: String,
    },
    Notice {
        level: String,
        message: String,
    },
    Done {
        model: String,
        stop_reason: String,
    },
    TerminalOutput {
        session_id: String,
        chunk: String,
    },
    Error {
        message: String,
    },
    /// Token usage after an LLM turn (purely informational).
    ContextUsage {
        prompt_tokens: u64,
        total_tokens: u64,
        context_window: u64,
    },
    /// Deep-research progress side channel.
    ResearchProgress {
        stage: String,
    },
    /// v2: first event of every run.
    RunStart {
        model: String,
        inbox: Vec<InboxItem>,
    },
    /// v2: last event of a run; the stream closes after it.
    RunEnd {
        status: String,
    },
    /// v2: nothing running and nothing to replay; the stream closes.
    Idle,
    /// An event type this client doesn't know (newer server).
    Unknown {
        kind: String,
    },
}

/// One NDJSON line: the event plus its v2 `seq` (absent on legacy streams).
#[derive(Debug, Clone, PartialEq)]
pub struct SeqEvent {
    pub seq: Option<u64>,
    pub event: StreamEvent,
}

/// Wire-format NDJSON events from the Python agent (matches `stream_events.py`
/// plus the Sessions API v2 run events).
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type")]
pub enum AgentNdjsonEvent {
    #[serde(rename = "model_info")]
    ModelInfo { model: String },
    #[serde(rename = "delta")]
    Delta {
        #[serde(default)]
        content: String,
    },
    #[serde(rename = "thinking")]
    Thinking {
        #[serde(default)]
        content: String,
    },
    #[serde(rename = "tool_call_start")]
    ToolCallStart {
        index: u64,
        #[serde(default)]
        name: String,
    },
    #[serde(rename = "tool_call_delta")]
    ToolCallDelta {
        index: u64,
        #[serde(default)]
        name: String,
        #[serde(default)]
        delta: String,
    },
    #[serde(rename = "tool_call")]
    ToolCall {
        name: String,
        #[serde(default)]
        arguments: String,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        name: String,
        #[serde(default)]
        result: String,
    },
    #[serde(rename = "tool_pending")]
    ToolPending {
        decision_id: String,
        name: String,
        #[serde(default)]
        arguments: String,
        #[serde(default)]
        remember_supported: bool,
        #[serde(default)]
        remember_pattern: Option<String>,
        #[serde(default)]
        warning: String,
    },
    #[serde(rename = "notice")]
    Notice {
        #[serde(default)]
        level: String,
        #[serde(default)]
        message: String,
    },
    #[serde(rename = "done")]
    Done {
        #[serde(default)]
        model: String,
        #[serde(default)]
        stop_reason: String,
    },
    #[serde(rename = "error")]
    Error { message: String },
    #[serde(rename = "terminal_output")]
    TerminalOutput {
        #[serde(default)]
        session_id: String,
        #[serde(default)]
        chunk: String,
    },
    #[serde(rename = "context_usage")]
    ContextUsage {
        #[serde(default)]
        prompt_tokens: u64,
        #[serde(default)]
        total_tokens: u64,
        #[serde(default)]
        context_window: u64,
    },
    #[serde(rename = "research_progress")]
    ResearchProgress {
        #[serde(default)]
        stage: String,
    },
    #[serde(rename = "run_start")]
    RunStart {
        #[serde(default)]
        model: Option<String>,
        #[serde(default)]
        inbox: Vec<InboxItem>,
    },
    #[serde(rename = "run_end")]
    RunEnd {
        #[serde(default)]
        status: String,
    },
    #[serde(rename = "idle")]
    Idle,
    #[serde(other)]
    Unknown,
}

impl From<AgentNdjsonEvent> for StreamEvent {
    fn from(ev: AgentNdjsonEvent) -> Self {
        match ev {
            AgentNdjsonEvent::ModelInfo { model } => StreamEvent::ModelInfo { model },
            AgentNdjsonEvent::Delta { content } => StreamEvent::Delta { content },
            AgentNdjsonEvent::Thinking { content } => StreamEvent::Thinking { content },
            AgentNdjsonEvent::ToolCallStart { index, name } => StreamEvent::ToolCallStart {
                index: index as u32,
                name,
            },
            AgentNdjsonEvent::ToolCallDelta { index, name, delta } => StreamEvent::ToolCallDelta {
                index: index as u32,
                name,
                delta,
            },
            AgentNdjsonEvent::ToolCall { name, arguments } => {
                StreamEvent::ToolCall { name, arguments }
            }
            AgentNdjsonEvent::ToolResult { name, result } => {
                StreamEvent::ToolResult { name, result }
            }
            AgentNdjsonEvent::ToolPending {
                decision_id,
                name,
                arguments,
                remember_supported,
                remember_pattern,
                warning,
            } => StreamEvent::ToolPending {
                decision_id,
                name,
                arguments,
                remember_supported,
                remember_pattern: remember_pattern.filter(|p| !p.trim().is_empty()),
                warning,
            },
            AgentNdjsonEvent::Notice { level, message } => StreamEvent::Notice { level, message },
            AgentNdjsonEvent::Done { model, stop_reason } => {
                StreamEvent::Done { model, stop_reason }
            }
            AgentNdjsonEvent::Error { message } => StreamEvent::Error { message },
            AgentNdjsonEvent::TerminalOutput { session_id, chunk } => {
                StreamEvent::TerminalOutput { session_id, chunk }
            }
            AgentNdjsonEvent::ContextUsage {
                prompt_tokens,
                total_tokens,
                context_window,
            } => StreamEvent::ContextUsage {
                prompt_tokens,
                total_tokens,
                context_window,
            },
            AgentNdjsonEvent::ResearchProgress { stage } => StreamEvent::ResearchProgress { stage },
            AgentNdjsonEvent::RunStart { model, inbox } => StreamEvent::RunStart {
                model: model.unwrap_or_default(),
                inbox,
            },
            AgentNdjsonEvent::RunEnd { status } => StreamEvent::RunEnd { status },
            AgentNdjsonEvent::Idle => StreamEvent::Idle,
            AgentNdjsonEvent::Unknown => StreamEvent::Unknown {
                kind: String::new(),
            },
        }
    }
}

/// Parse one NDJSON line. Blank and non-JSON lines give `None`; unknown event
/// types (or known ones with unexpected fields) become `StreamEvent::Unknown`
/// instead of being dropped silently.
pub fn parse_event_line(line: &str) -> Option<SeqEvent> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    let value: Value = serde_json::from_str(line).ok()?;
    let seq = value.get("seq").and_then(Value::as_u64);
    let kind = value
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let event = match serde_json::from_value::<AgentNdjsonEvent>(value) {
        Ok(AgentNdjsonEvent::Unknown) | Err(_) => StreamEvent::Unknown { kind },
        Ok(event) => event.into(),
    };
    Some(SeqEvent { seq, event })
}

/// NDJSON event stream (legacy `POST /chat/stream` or v2
/// `GET /chats/{id}/events`). Ends at EOF or on a read error.
pub struct NdjsonStream<R = reqwest::blocking::Response> {
    reader: BufReader<R>,
}

impl<R: std::io::Read> NdjsonStream<R> {
    pub fn new(reader: R) -> Self {
        Self {
            reader: BufReader::new(reader),
        }
    }
}

impl<R: std::io::Read> Iterator for NdjsonStream<R> {
    type Item = SeqEvent;

    fn next(&mut self) -> Option<SeqEvent> {
        loop {
            let mut line = String::new();
            match self.reader.read_line(&mut line) {
                Ok(0) | Err(_) => return None,
                Ok(_) => {}
            }
            if let Some(event) = parse_event_line(&line) {
                return Some(event);
            }
        }
    }
}

impl ApiClient {
    pub fn new(base_url: impl Into<String>) -> Result<Self> {
        let client = Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(180))
            .build()
            .context("failed to build HTTP client")?;
        // A single agent run can take many minutes (large file writes, long
        // reasoning). Rely on the connect timeout plus a generous total
        // budget; v2 streams reconnect with `after=<seq>` when it trips.
        let stream_client = Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(1800))
            .build()
            .context("failed to build streaming client")?;
        Ok(Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            client,
            stream_client,
        })
    }

    pub fn health(&self) -> Result<HealthResponse> {
        self.get("/health")
    }

    pub fn models(&self) -> Result<ModelsResponse> {
        self.get("/models")
    }

    pub fn inference_models(&self) -> Result<InferenceModelsResponse> {
        self.get("/inference/models")
    }

    pub fn tools(&self) -> Result<ToolsResponse> {
        self.get("/tools")
    }

    pub fn chats(&self) -> Result<ChatsResponse> {
        self.get("/chats")
    }

    pub fn load_chat(&self, chat_id: &str) -> Result<ChatEnvelope> {
        self.get(&format!("/chats/{chat_id}"))
    }

    /// `remember_pattern` (with `remember`) stores a pattern such as
    /// `python3 -m pytest *` instead of the exact command.
    pub fn confirm_tool(
        &self,
        decision_id: &str,
        approved: bool,
        remember: bool,
        remember_pattern: Option<&str>,
    ) -> Result<()> {
        let mut body =
            json!({ "decision_id": decision_id, "approved": approved, "remember": remember });
        if let Some(pattern) = remember_pattern.filter(|_| remember) {
            body["remember_pattern"] = json!(pattern);
        }
        let _: Value = self.post("/chat/confirm", &body)?;
        Ok(())
    }

    pub fn create_chat(&self, title: &str, workspace: &str) -> Result<ChatEnvelope> {
        self.post(
            "/chats",
            &json!({
                "title": title,
                "meta": {
                    "workspace": workspace,
                    "client": "ca-tui"
                }
            }),
        )
    }

    pub fn chat(&self, prompt: &str, task: &str, workspace: &str) -> Result<ChatResponse> {
        self.post(
            "/chat",
            &ChatPayload {
                prompt,
                task,
                workspace,
            },
        )
    }

    /// Legacy `POST /chat/stream`: the client sends the whole history. Only
    /// used against servers without the Sessions API v2.
    pub fn chat_stream(
        &self,
        chat_id: Option<String>,
        messages: Vec<ChatMessage>,
        meta: Value,
        task: &str,
        workspace: &str,
    ) -> Result<NdjsonStream> {
        let payload = StructuredChatPayload {
            chat: StructuredChat {
                id: chat_id,
                messages,
                meta,
            },
            task,
            workspace,
        };
        let url = format!("{}/chat/stream", self.base_url);
        let response = auth::authorize(self.stream_client.post(&url).json(&payload))
            .send()
            .with_context(|| format!("cannot reach {url} — {BACKEND_HINT}"))?;
        Ok(NdjsonStream::new(check_status(response)?))
    }

    // ── Sessions API v2 ─────────────────────────────────────────────

    /// `POST /projects {root}` — idempotent per resolved root.
    pub fn create_project(&self, root: &str) -> Result<Project> {
        self.post("/projects", &json!({ "root": root }))
    }

    /// `POST /projects/{id}/chats {title}` — an empty chat in that project.
    pub fn create_project_chat(&self, project_id: &str, title: &str) -> Result<ChatSummary> {
        self.post(
            &format!("/projects/{project_id}/chats"),
            &json!({ "title": title }),
        )
    }

    /// Create a chat for `workspace`: a project chat on v2 servers, or the
    /// legacy `POST /chats` on older ones.
    pub fn new_chat(&self, title: &str, workspace: &str) -> Result<NewChat> {
        match self.create_project(workspace) {
            Ok(project) => {
                let chat = self.create_project_chat(&project.id, title)?;
                let title = if chat.title.is_empty() {
                    title.to_string()
                } else {
                    chat.title
                };
                Ok(NewChat {
                    id: chat.id,
                    title,
                    v2: true,
                })
            }
            Err(err) if is_missing_route(&err) => {
                let chat = self.create_chat(title, workspace)?.chat;
                Ok(NewChat {
                    id: chat.id.unwrap_or_default(),
                    title: title.to_string(),
                    v2: false,
                })
            }
            Err(err) => Err(err),
        }
    }

    /// `POST /chats/{id}/messages` — the server appends the user message and
    /// starts a run (`202`); `409` if one is already active.
    pub fn post_message(
        &self,
        chat_id: &str,
        text: &str,
        mode: Option<&str>,
        model: Option<&str>,
    ) -> Result<RunAccepted> {
        self.post(
            &format!("/chats/{chat_id}/messages"),
            &message_body(text, mode, model),
        )
    }

    /// `GET /chats/{id}/events?after=<seq>` — replay + live NDJSON until
    /// `run_end` (or a single `idle`).
    pub fn chat_events(&self, chat_id: &str, after: u64) -> Result<NdjsonStream> {
        let url = format!("{}{}", self.base_url, events_path(chat_id, after));
        let response = auth::authorize(self.stream_client.get(&url))
            .send()
            .with_context(|| format!("cannot reach {url} — {BACKEND_HINT}"))?;
        Ok(NdjsonStream::new(check_status(response)?))
    }

    /// `POST /chats/{id}/cancel` — true if an active run was asked to stop.
    pub fn cancel_chat(&self, chat_id: &str) -> Result<bool> {
        let url = format!("{}/chats/{chat_id}/cancel", self.base_url);
        let response = auth::authorize(
            self.client
                .post(&url)
                .json(&json!({}))
                .timeout(Duration::from_secs(5)),
        )
        .send()
        .with_context(|| format!("cannot reach {url} — {BACKEND_HINT}"))?;
        let value: Value = decode_response(response)?;
        Ok(value
            .get("cancelled")
            .and_then(Value::as_bool)
            .unwrap_or(false))
    }

    pub fn tool(&self, name: &str, arguments: Value) -> Result<ToolResponse> {
        self.post("/tool", &json!({ "name": name, "arguments": arguments }))
    }

    pub fn index(&self, path: &str) -> Result<Value> {
        self.post("/index", &json!({ "path": path }))
    }

    fn get<T>(&self, path: &str) -> Result<T>
    where
        T: for<'de> Deserialize<'de>,
    {
        let url = format!("{}{}", self.base_url, path);
        let response = auth::authorize(self.client.get(&url))
            .send()
            .with_context(|| format!("cannot reach {url} — {BACKEND_HINT}"))?;
        decode_response(response)
    }

    fn post<T, B>(&self, path: &str, body: &B) -> Result<T>
    where
        T: for<'de> Deserialize<'de>,
        B: Serialize + ?Sized,
    {
        let url = format!("{}{}", self.base_url, path);
        let response = auth::authorize(self.client.post(&url).json(body))
            .send()
            .with_context(|| format!("cannot reach {url} — {BACKEND_HINT}"))?;
        decode_response(response)
    }
}

/// Pass 2xx responses through; turn others into an [`HttpError`].
fn check_status(response: reqwest::blocking::Response) -> Result<reqwest::blocking::Response> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.text().unwrap_or_default();
    Err(HttpError {
        status: status.as_u16(),
        body,
    }
    .into())
}

fn decode_response<T>(response: reqwest::blocking::Response) -> Result<T>
where
    T: for<'de> Deserialize<'de>,
{
    let response = check_status(response)?;
    let body = response.text().context("failed to read response body")?;
    serde_json::from_str(&body).context("failed to decode response")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> SeqEvent {
        parse_event_line(line).expect("event")
    }

    #[test]
    fn parses_v2_run_events_with_seq() {
        let start = parse(
            r#"{"seq": 1, "run_id": "r_1", "type": "run_start", "user_text": "hi", "mode": "agent", "model": "qwen3:8b"}"#,
        );
        assert_eq!(start.seq, Some(1));
        assert_eq!(
            start.event,
            StreamEvent::RunStart {
                model: "qwen3:8b".into(),
                inbox: vec![]
            }
        );
        let null_model = parse(r#"{"seq": 2, "type": "run_start", "model": null}"#);
        assert_eq!(
            null_model.event,
            StreamEvent::RunStart {
                model: String::new(),
                inbox: vec![]
            }
        );
        let with_inbox = parse(
            r#"{"seq": 3, "type": "run_start", "inbox": [{"from_chat_id": "c2", "from_title": "Other", "text": "ping"}]}"#,
        );
        match with_inbox.event {
            StreamEvent::RunStart { inbox, .. } => {
                assert_eq!(inbox.len(), 1);
                assert_eq!(inbox[0].from_title.as_deref(), Some("Other"));
                assert_eq!(inbox[0].text.as_deref(), Some("ping"));
            }
            other => panic!("unexpected {other:?}"),
        }
        let delta = parse(r#"{"seq": 17, "run_id": "r_1", "type": "delta", "content": "…"}"#);
        assert_eq!(delta.seq, Some(17));
        assert_eq!(
            delta.event,
            StreamEvent::Delta {
                content: "…".into()
            }
        );
        let end =
            parse(r#"{"seq": 40, "run_id": "r_1", "type": "run_end", "status": "cancelled"}"#);
        assert_eq!(
            end.event,
            StreamEvent::RunEnd {
                status: "cancelled".into()
            }
        );
        let idle = parse(r#"{"type": "idle", "seq": 40}"#);
        assert_eq!(idle.seq, Some(40));
        assert_eq!(idle.event, StreamEvent::Idle);
    }

    #[test]
    fn parses_informational_events() {
        assert_eq!(
            parse(
                r#"{"type":"context_usage","prompt_tokens":1200,"completion_tokens":30,"total_tokens":1230,"context_window":32768}"#
            )
            .event,
            StreamEvent::ContextUsage {
                prompt_tokens: 1200,
                total_tokens: 1230,
                context_window: 32768
            }
        );
        assert_eq!(
            parse(r#"{"type":"research_progress","chat_id":"c","report_id":"r","stage":"plan_ready","detail":{}}"#)
                .event,
            StreamEvent::ResearchProgress {
                stage: "plan_ready".into()
            }
        );
    }

    #[test]
    fn unknown_or_malformed_events_are_kept_as_unknown() {
        let unknown = parse(r#"{"seq": 5, "type": "brand_new_event", "x": 1}"#);
        assert_eq!(unknown.seq, Some(5));
        assert_eq!(
            unknown.event,
            StreamEvent::Unknown {
                kind: "brand_new_event".into()
            }
        );
        // Known type, missing required field.
        assert_eq!(
            parse(r#"{"type": "tool_pending", "name": "bash"}"#).event,
            StreamEvent::Unknown {
                kind: "tool_pending".into()
            }
        );
        assert_eq!(
            parse(r#"{"no_type": true}"#).event,
            StreamEvent::Unknown {
                kind: String::new()
            }
        );
        assert!(parse_event_line("").is_none());
        assert!(parse_event_line("   ").is_none());
        assert!(parse_event_line("not json").is_none());
    }

    #[test]
    fn legacy_events_have_no_seq() {
        let pending = parse(
            r#"{"type":"tool_pending","decision_id":"d1","name":"bash","arguments":"{}","remember_supported":true}"#,
        );
        assert_eq!(pending.seq, None);
        assert!(matches!(
            pending.event,
            StreamEvent::ToolPending { ref decision_id, remember_supported: true, remember_pattern: None, .. } if decision_id == "d1"
        ));
        let with_pattern = parse(
            r#"{"type":"tool_pending","decision_id":"d2","name":"bash","arguments":"{}","remember_supported":true,"remember_pattern":"npm run build *"}"#,
        );
        assert!(matches!(
            with_pattern.event,
            StreamEvent::ToolPending { remember_pattern: Some(ref p), .. } if p == "npm run build *"
        ));
        assert_eq!(
            parse(r#"{"type":"done","model":"m","stop_reason":"completed"}"#).event,
            StreamEvent::Done {
                model: "m".into(),
                stop_reason: "completed".into()
            }
        );
    }

    #[test]
    fn decodes_legacy_tool_indices_and_empty_patterns() {
        assert!(matches!(
            parse(r#"{"type":"tool_call_delta","index":4294967297}"#).event,
            StreamEvent::ToolCallDelta { index: 1, .. }
        ));
        assert!(matches!(
            parse(r#"{"type":"tool_call_start","index":-1}"#).event,
            StreamEvent::Unknown { kind } if kind == "tool_call_start"
        ));
        assert!(matches!(
            parse(
                r#"{"type":"tool_pending","decision_id":"d","name":"bash","remember_pattern":"  "}"#
            )
            .event,
            StreamEvent::ToolPending {
                remember_pattern: None,
                ..
            }
        ));
    }

    #[test]
    fn ndjson_stream_skips_noise_and_keeps_order() {
        let body = concat!(
            "{\"seq\":1,\"type\":\"run_start\",\"model\":\"m\"}\n",
            "\n",
            "garbage\n",
            "{\"seq\":2,\"type\":\"mystery\"}\n",
            "{\"seq\":3,\"type\":\"delta\",\"content\":\"hi\"}\n",
            "{\"seq\":4,\"type\":\"run_end\",\"status\":\"completed\"}",
        );
        let events: Vec<SeqEvent> = NdjsonStream::new(body.as_bytes()).collect();
        let seqs: Vec<Option<u64>> = events.iter().map(|e| e.seq).collect();
        assert_eq!(seqs, vec![Some(1), Some(2), Some(3), Some(4)]);
        assert!(matches!(events[1].event, StreamEvent::Unknown { .. }));
        assert_eq!(
            events[3].event,
            StreamEvent::RunEnd {
                status: "completed".into()
            }
        );
    }

    #[test]
    fn builds_v2_requests() {
        assert_eq!(
            message_body("hello", None, Some("code")),
            json!({"text": "hello", "model": "code"})
        );
        assert_eq!(
            message_body("hello", Some("plan"), None),
            json!({"text": "hello", "mode": "plan"})
        );
        assert_eq!(message_body("x", Some(""), Some("")), json!({"text": "x"}));
        assert_eq!(events_path("abc_1", 0), "/chats/abc_1/events?after=0");
        assert_eq!(events_path("abc_1", 17), "/chats/abc_1/events?after=17");
    }

    #[test]
    fn http_error_classification() {
        let old_server = HttpError {
            status: 404,
            body: r#"{"error": "not_found"}"#.into(),
        };
        assert!(old_server.is_missing_route());
        let html_404 = HttpError {
            status: 404,
            body: "<html>nope</html>".into(),
        };
        assert!(html_404.is_missing_route());
        let missing_chat = HttpError {
            status: 404,
            body: r#"{"error": "chat_not_found"}"#.into(),
        };
        assert!(!missing_chat.is_missing_route());
        let busy = HttpError {
            status: 409,
            body: r#"{"error": "busy"}"#.into(),
        };
        assert!(busy.is_busy());
        assert_eq!(busy.code().as_deref(), Some("busy"));

        let err: anyhow::Error = old_server.into();
        assert!(is_missing_route(&err));
        assert!(!is_busy(&err));
        let wrapped = anyhow::Error::from(busy).context("posting message");
        assert!(is_busy(&wrapped));
        assert!(!is_missing_route(&anyhow::anyhow!("connection refused")));
    }
}
