//! A tools-only MCP client. One in-flight request per server. Never replay a call.
mod transport;
use async_trait::async_trait;
use r_runtime_model::{ToolCall, ToolDefinition};
use r_runtime_tools::{SourceTool, ToolError, ToolSource};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, Mutex as StdMutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};
use tokio::{sync::Mutex, time::timeout};
use tokio_util::sync::CancellationToken;
use transport::Transport;

const VERSION: &str = "2025-11-25";
const LIMIT: usize = 4 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServer {
    pub name: String,
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    pub url: Option<String>,
    pub allow_tools: Option<HashSet<String>>,
    #[serde(default)]
    pub deny_tools: HashSet<String>,
    pub timeout_ms: u64,
    pub discovery_timeout_ms: u64,
    #[serde(default)]
    pub tool_timeouts_ms: HashMap<String, u64>,
    #[serde(default)]
    pub parallel_safe_tools: HashSet<String>,
}

impl McpServer {
    fn allows(&self, name: &str) -> bool {
        !self.deny_tools.contains(name)
            && self
                .allow_tools
                .as_ref()
                .is_none_or(|names| names.contains(name))
    }
}

fn invalid(reason: &str) -> ToolError {
    ToolError::InvalidRegistration(reason.into())
}

fn namespaced(server: &str, raw: &str) -> Result<String, ToolError> {
    if raw.trim().is_empty() || raw.chars().any(char::is_control) || raw.len() > 128 {
        return Err(invalid("invalid MCP tool name"));
    }
    let safe: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let name = format!("mcp__{server}__{safe}");
    if name.len() > 128 {
        return Err(invalid("namespaced MCP tool name exceeds 128 bytes"));
    }
    Ok(name)
}

pub struct McpClient {
    config: McpServer,
    /// Shared so multiple in-flight calls can multiplex request IDs. The
    /// synchronous lock lets a dropped call future invalidate the session.
    session: StdMutex<Option<Arc<Session>>>,
    /// Serializes connection and listing without blocking in-flight calls.
    discovery: Mutex<()>,
}

struct SessionGuard<'a> {
    client: &'a McpClient,
    session: Arc<Session>,
    armed: bool,
}

impl Drop for SessionGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut slot = self.client.session.lock().unwrap();
            if slot
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &self.session))
            {
                *slot = None;
            }
        }
    }
}

impl McpClient {
    pub fn new(config: McpServer) -> Result<Self, ToolError> {
        if config.name.is_empty()
            || config.name.len() > 120
            || config.name.contains("__")
            || !config
                .name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(invalid("invalid MCP server name"));
        }
        match (&config.command, &config.url) {
            (Some(c), None) if !c.trim().is_empty() => {}
            (None, Some(url))
                if config.args.is_empty()
                    && config.env.is_empty()
                    && reqwest::Url::parse(url).is_ok_and(|url| {
                        matches!(url.scheme(), "http" | "https")
                            && url.host().is_some()
                            && url.username().is_empty()
                            && url.password().is_none()
                            && url.fragment().is_none()
                    }) => {}
            _ => return Err(invalid("expected an MCP command or HTTP(S) endpoint")),
        }
        if ![config.timeout_ms, config.discovery_timeout_ms]
            .iter()
            .chain(config.tool_timeouts_ms.values())
            .all(|ms| (1..=600000).contains(ms))
        {
            return Err(invalid("invalid MCP timeout"));
        }
        Ok(Self {
            config,
            session: StdMutex::new(None),
            discovery: Mutex::new(()),
        })
    }

    /// Close any open stdio child process or HTTP SSE listener. Idempotent.
    pub async fn close(&self) {
        let session = self.session.lock().unwrap().take();
        if let Some(session) = session
            && let Ok(mut session) = Arc::try_unwrap(session)
        {
            session.transport.close().await;
        }
    }

    // Discovery serializes connect and listing. A cancelled or failed listing
    // drops its temporary session, which kills the stdio child.
    async fn discover(&self) -> Result<Vec<SourceTool>, ToolError> {
        let _discovery = self.discovery.lock().await;
        let existing = { self.session.lock().unwrap().clone() };
        let mut session = match existing {
            Some(session) if session.transport.live() => session,
            _ => Arc::new(Session::connect(&self.config).await?),
        };
        let tools = match session.list(&self.config).await {
            Err(Failure::Expired) => {
                session = Arc::new(Session::connect(&self.config).await?);
                session.list(&self.config).await
            }
            result => result,
        }
        .map_err(|e| e.tool(&self.config.name))?;
        *self.session.lock().unwrap() = Some(session);
        Ok(tools)
    }

    async fn invoke(&self, session: &Session, raw: &str, arguments: Value) -> Rpc<Value> {
        let response = session
            .request("tools/call", json!({"name":raw,"arguments":arguments}))
            .await;
        let mut value = response?;
        if !value["content"].is_array() || value.get("isError").is_some_and(|v| !v.is_boolean()) {
            return Err(Failure::Protocol);
        }
        if value["isError"] == true {
            return Err(Failure::Remote);
        }
        // Do not forward client-only metadata or server-specific envelope fields.
        if let Some(fields) = value.as_object_mut() {
            fields.retain(|key, _| {
                matches!(key.as_str(), "content" | "structuredContent" | "isError")
            });
        }
        Ok(value)
    }
}

#[async_trait]
impl ToolSource for McpClient {
    async fn list(&self) -> Result<Vec<SourceTool>, ToolError> {
        timeout(
            Duration::from_millis(self.config.discovery_timeout_ms),
            self.discover(),
        )
        .await
        .map_err(|_| ToolError::Timeout(self.config.name.clone()))?
    }

    async fn call(
        &self,
        raw: &str,
        call: ToolCall,
        arguments: Value,
        cancellation: CancellationToken,
    ) -> Result<Value, ToolError> {
        if !self.config.allows(raw) || namespaced(&self.config.name, raw)? != call.name {
            return Err(ToolError::UnknownTool(call.name));
        }
        let ms = self
            .config
            .tool_timeouts_ms
            .get(raw)
            .unwrap_or(&self.config.timeout_ms);
        let session = self
            .session
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| Failure::Transport.tool(&call.name))?;
        // Dropping this future (cancellation) or a timeout clears the shared
        // slot; the last reference then kills a stdio child.
        let mut guard = SessionGuard {
            client: self,
            session: session.clone(),
            armed: true,
        };
        let response = tokio::select! {
            biased;
            _ = cancellation.cancelled() => {
                return Err(ToolError::Cancelled(call.name));
            }
            result = timeout(Duration::from_millis(*ms), self.invoke(&session, raw, arguments)) => {
                match result {
                    Err(_) => return Err(ToolError::Timeout(call.name.clone())),
                    Ok(response) => response,
                }
            }
        };
        match response {
            Ok(value) => {
                guard.armed = false;
                Ok(value)
            }
            Err(Failure::Remote) => {
                guard.armed = false;
                Err(Failure::Remote.tool(&call.name))
            }
            Err(error) => Err(error.tool(&call.name)),
        }
    }
}

// Never include URLs, child output, arguments, remote errors or headers in diagnostics.
#[derive(Debug, PartialEq, Eq)]
enum Failure {
    Transport,
    Expired,
    Protocol,
    Remote,
    Collision,
}
type Rpc<T> = Result<T, Failure>;
impl Failure {
    fn tool(&self, name: &str) -> ToolError {
        let message = match self {
            Self::Transport => "MCP transport closed or unavailable",
            Self::Expired => "MCP session expired",
            Self::Protocol => "invalid MCP message or unsupported capabilities",
            Self::Remote => "MCP server reported an error",
            Self::Collision => return invalid("invalid or duplicate namespaced MCP tool name"),
        };
        ToolError::Execution {
            tool: name.into(),
            message: message.into(),
        }
    }
}

struct Session {
    transport: Transport,
    next_id: AtomicU64,
    dirty: Arc<AtomicBool>,
    tools: StdMutex<Vec<SourceTool>>,
}

impl Session {
    async fn connect(config: &McpServer) -> Result<Self, ToolError> {
        let dirty = Arc::new(AtomicBool::new(true));
        let transport =
            Transport::open(config, dirty.clone()).map_err(|_| ToolError::WorkerFailedToStart {
                tool: config.name.clone(),
                message: "could not start MCP transport".into(),
            })?;
        let mut session = Self {
            transport,
            next_id: AtomicU64::new(0),
            dirty,
            tools: StdMutex::new(Vec::new()),
        };
        session
            .initialize()
            .await
            .map_err(|e| e.tool(&config.name))?;
        Ok(session)
    }

    async fn initialize(&mut self) -> Rpc<()> {
        let init = self
            .request(
                "initialize",
                json!({
                    "protocolVersion":VERSION,"capabilities":{},
                    "clientInfo":{"name":"r-runtime","version":env!("CARGO_PKG_VERSION")}
                }),
            )
            .await?;
        let version = init["protocolVersion"].as_str().ok_or(Failure::Protocol)?;
        let tools = &init["capabilities"]["tools"];
        if !matches!(
            version,
            VERSION | "2025-06-18" | "2025-03-26" | "2024-11-05"
        ) || !tools.is_object()
            || tools.get("listChanged").is_some_and(|v| !v.is_boolean())
        {
            return Err(Failure::Protocol);
        }
        self.transport
            .initialized(version, tools["listChanged"] == true)
            .await
    }

    async fn request(&self, method: &str, params: Value) -> Rpc<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let frame = json!({"jsonrpc":"2.0","method":method,"params":params,"id":id});
        let response = self.transport.exchange(frame).await?;
        if response["jsonrpc"] != "2.0" || response["id"] != id || response.get("method").is_some()
        {
            return Err(Failure::Protocol);
        }
        match (response.get("error"), response.get("result")) {
            (Some(error), None) if error["code"].is_i64() && error["message"].is_string() => {
                Err(Failure::Remote)
            }
            (None, Some(result)) if result.is_object() => Ok(result.clone()),
            _ => Err(Failure::Protocol),
        }
    }

    async fn list(&self, config: &McpServer) -> Rpc<Vec<SourceTool>> {
        if !self.dirty.swap(false, Ordering::AcqRel) {
            return Ok(self.tools.lock().unwrap().clone());
        }
        let mut seen = HashSet::new();
        let mut cursors = HashSet::new();
        let mut params = json!({});
        let mut tools = vec![];
        let mut remaining = LIMIT;
        // Bound aggregate bytes as well as individual messages and page count.
        for _ in 0..128 {
            let result = self.request("tools/list", params).await?;
            remaining = remaining
                .checked_sub(result.to_string().len())
                .ok_or(Failure::Protocol)?;
            for item in result["tools"].as_array().ok_or(Failure::Protocol)? {
                let raw = item["name"].as_str().ok_or(Failure::Protocol)?;
                if !config.allows(raw) {
                    continue;
                }
                let name = namespaced(&config.name, raw).map_err(|_| Failure::Collision)?;
                if !seen.insert(name.clone()) {
                    return Err(Failure::Collision);
                }
                if item["inputSchema"]["type"] != "object" || tools.len() >= 4096 {
                    return Err(Failure::Protocol);
                }
                tools.push(SourceTool {
                    definition: ToolDefinition {
                        name,
                        description: item["description"].as_str().unwrap_or_default().into(),
                        parameters: item["inputSchema"].clone(),
                    },
                    original_name: raw.into(),
                    timeout_ms: *config
                        .tool_timeouts_ms
                        .get(raw)
                        .unwrap_or(&config.timeout_ms),
                    parallel_safe: config.parallel_safe_tools.contains(raw),
                });
            }
            match result.get("nextCursor") {
                None | Some(Value::Null) => {
                    *self.tools.lock().unwrap() = tools.clone();
                    return Ok(tools);
                }
                Some(Value::String(cursor)) if cursors.insert(cursor.clone()) => {
                    params = json!({"cursor":cursor})
                }
                _ => return Err(Failure::Protocol),
            }
        }
        Err(Failure::Protocol)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn safe_names_are_bounded() {
        assert_eq!(namespaced("db", "a.b").unwrap(), "mcp__db__a_b");
        for name in ["", "\n", &"x".repeat(126)] {
            assert!(namespaced("db", name).is_err())
        }
    }
}
