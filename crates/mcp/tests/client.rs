use r_runtime_mcp::McpClient;
use r_runtime_model::ToolCall;
use r_runtime_tools::{ToolError, ToolSource};
use serde_json::{Value, json};
use std::{process::Stdio, time::Duration};
use tokio::{
    io::{AsyncBufReadExt, BufReader},
    process::Command,
};
use tokio_util::sync::CancellationToken;

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixture.py");

fn client(mode: &str, ms: u64) -> McpClient {
    let mut config = if mode.starts_with("http://") {
        json!({"url":mode})
    } else {
        json!({"command":"python3","args":[FIXTURE,mode]})
    };
    config["name"] = json!("test");
    config["timeout_ms"] = json!(ms);
    config["discovery_timeout_ms"] = json!(5000);
    McpClient::new(serde_json::from_value(config).unwrap()).unwrap()
}

async fn call(
    client: &McpClient,
    action: &str,
    token: CancellationToken,
) -> Result<Value, ToolError> {
    let args = json!({"action":action});
    client
        .call(
            "echo.it",
            ToolCall {
                id: "test".into(),
                name: "mcp__test__echo_it".into(),
                arguments: args.to_string(),
            },
            args,
            token,
        )
        .await
}

async fn exercise(client: McpClient) {
    for _ in 0..2 {
        let tools = client.list().await.unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].definition.name, "mcp__test__echo_it");
        assert_eq!(tools[1].original_name, "other");
    }
    for action in ["error", "fail"] {
        let error = call(&client, action, CancellationToken::new())
            .await
            .unwrap_err();
        assert!(!error.to_string().contains("private-canary"));
    }
    let result = call(&client, "change", CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(result["structuredContent"]["lists"], 1);
    assert!(result.get("_meta").is_none());
    assert!(!result.to_string().contains("private-canary"));
    assert_eq!(client.list().await.unwrap()[0].original_name, "new");
}

#[tokio::test]
async fn stdio_pagination_cache_and_notifications() {
    exercise(client("stdio", 2000)).await;
}

#[tokio::test]
async fn http_session_json_and_event_stream() {
    let mut server = Command::new("python3")
        .args([FIXTURE, "http"])
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut url = String::new();
    BufReader::new(server.stdout.take().unwrap())
        .read_line(&mut url)
        .await
        .unwrap();
    exercise(client(url.trim(), 2000)).await;
    server.kill().await.unwrap();
}

#[tokio::test]
async fn rejects_invalid_peers_and_collisions() {
    for mode in [
        "broken",
        "oversize",
        "version",
        "missing",
        "cycle",
        "badid",
        "collision",
        "badcap",
        "emptyname",
        "longname",
        "controlname",
        "toomany",
    ] {
        let result = client(mode, 1000).list().await;
        assert!(result.is_err(), "{mode}");
        if matches!(mode, "collision" | "emptyname" | "longname" | "controlname") {
            assert!(
                matches!(result, Err(ToolError::InvalidRegistration(_))),
                "{mode}"
            )
        }
    }
}

#[tokio::test]
async fn accepts_older_protocol_and_optional_list_changed() {
    for mode in ["oldversion", "nochange"] {
        let tools = client(mode, 1000).list().await.unwrap();
        assert_eq!(tools.len(), 2, "{mode}");
    }
}

#[tokio::test]
async fn discovery_timeout_bounds_connection_and_initialization() {
    let config = json!({
        "name": "test", "command": "python3", "args": [FIXTURE, "hang"],
        "timeout_ms": 1000, "discovery_timeout_ms": 120
    });
    let client = McpClient::new(serde_json::from_value(config).unwrap()).unwrap();
    let started = std::time::Instant::now();
    let error = client.list().await.err().unwrap();
    assert!(
        matches!(&error, ToolError::Timeout(name) if name == "test"),
        "{error}"
    );
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[tokio::test]
async fn tool_filters_and_timeout_overrides_are_applied() {
    let config = json!({
        "name": "test", "command": "python3", "args": [FIXTURE, "stdio"],
        "timeout_ms": 2000, "discovery_timeout_ms": 5000,
        "allow_tools": ["other"], "tool_timeouts_ms": {"other": 750}
    });
    let client = McpClient::new(serde_json::from_value(config).unwrap()).unwrap();
    let tools = client.list().await.unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].definition.name, "mcp__test__other");
    assert_eq!(tools[0].timeout_ms, 750);
    let args = json!({"action": "ok"});
    let error = client
        .call(
            "echo.it",
            ToolCall {
                id: "x".into(),
                name: "mcp__test__echo_it".into(),
                arguments: args.to_string(),
            },
            args,
            CancellationToken::new(),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, ToolError::UnknownTool(_)));
}

#[tokio::test]
async fn http_rejects_redirects_bad_media_and_oversize_responses() {
    let peer = r#"
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        frame = json.loads(self.rfile.read(length)) if length else {}
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/ok")
            self.end_headers()
            return
        if self.path == "/badtype":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"{}")
            return
        if self.path == "/sse_oversize":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                self.wfile.write(b"data: " + b"x" * (4 * 1024 * 1024 + 1) + b"\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        method = frame.get("method")
        if method == "notifications/initialized":
            self.send_response(202)
            self.end_headers()
            return
        result = (
            {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
             "serverInfo": {"name": "peer", "version": "1"}}
            if method == "initialize" else {"tools": []}
        )
        body = json.dumps({"jsonrpc": "2.0", "id": frame.get("id"), "result": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
print(f"http://127.0.0.1:{server.server_port}", flush=True)
server.serve_forever()
"#;
    let mut server = Command::new("python3")
        .args(["-c", peer])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut base = String::new();
    BufReader::new(server.stdout.take().unwrap())
        .read_line(&mut base)
        .await
        .unwrap();
    let base = base.trim().to_owned();
    let client_for = |path: &str| {
        let config = json!({
            "name": "test", "url": format!("{base}{path}"),
            "timeout_ms": 2000, "discovery_timeout_ms": 2000
        });
        McpClient::new(serde_json::from_value(config).unwrap()).unwrap()
    };
    assert!(client_for("/ok").list().await.unwrap().is_empty());
    for path in ["/redirect", "/badtype", "/sse_oversize"] {
        let error = client_for(path).list().await.err().unwrap_or_else(|| {
            panic!("{path} should fail");
        });
        assert!(
            matches!(error, ToolError::Execution { .. }),
            "{path}: {error}"
        );
        assert!(!error.to_string().contains("127.0.0.1"), "{path}: {error}");
    }
    server.kill().await.unwrap();
}

#[tokio::test]
async fn malformed_call_result_drops_session_and_reconnects() {
    let client = client("stdio", 1000);
    client.list().await.unwrap();
    let error = call(&client, "badresult", CancellationToken::new())
        .await
        .unwrap_err();
    assert!(matches!(error, ToolError::Execution { .. }));
    assert_eq!(client.list().await.unwrap().len(), 2);
    let ok = call(&client, "ok", CancellationToken::new()).await.unwrap();
    assert_eq!(ok["structuredContent"]["lists"], 1);
}

#[tokio::test]
async fn crash_timeout_cancel_then_reconnect() {
    let client = client("stdio", 300);
    client.list().await.unwrap();
    assert!(matches!(
        call(&client, "crash", CancellationToken::new()).await,
        Err(ToolError::Execution { .. })
    ));
    client.list().await.unwrap();
    assert!(matches!(
        call(&client, "slow", CancellationToken::new()).await,
        Err(ToolError::Timeout(_))
    ));
    client.list().await.unwrap();
    let token = CancellationToken::new();
    let (result, ()) = tokio::join!(call(&client, "slow", token.clone()), async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        token.cancel();
    });
    assert!(matches!(result, Err(ToolError::Cancelled(_))));
    client.list().await.unwrap();
    call(&client, "ok", CancellationToken::new()).await.unwrap();
}

#[tokio::test]
async fn concurrent_calls_are_multiplexed_and_respect_parallel_flags() {
    let script = r#"
import json, sys, time
pending = []
for line in sys.stdin:
    frame = json.loads(line)
    method = frame.get("method")
    if method == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":frame["id"],"result":{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"p","version":"1"}}}), flush=True)
    elif method == "tools/list":
        print(json.dumps({"jsonrpc":"2.0","id":frame["id"],"result":{"tools":[{"name":"a","description":"a","inputSchema":{"type":"object"}},{"name":"b","description":"b","inputSchema":{"type":"object"}}]}}), flush=True)
    elif method == "tools/call":
        pending.append(frame)
        if len(pending) == 2:
            time.sleep(0.05)
            for item in reversed(pending):
                text = item["params"]["arguments"].get("action", "")
                print(json.dumps({"jsonrpc":"2.0","id":item["id"],"result":{"content":[{"type":"text","text":text}]}}), flush=True)
            pending = []
"#;
    let config = json!({
        "name": "test", "command": "python3", "args": ["-c", script],
        "timeout_ms": 2000, "discovery_timeout_ms": 2000,
        "parallel_safe_tools": ["a"]
    });
    let client =
        std::sync::Arc::new(McpClient::new(serde_json::from_value(config).unwrap()).unwrap());
    let tools = client.list().await.unwrap();
    let flags: Vec<_> = tools
        .iter()
        .map(|tool| (tool.original_name.as_str(), tool.parallel_safe))
        .collect();
    assert_eq!(flags, [("a", true), ("b", false)]);

    async fn invoke(
        client: std::sync::Arc<McpClient>,
        name: &'static str,
        action: &'static str,
    ) -> Result<Value, ToolError> {
        let args = json!({"action": action});
        client
            .call(
                name,
                ToolCall {
                    id: action.into(),
                    name: format!("mcp__test__{name}"),
                    arguments: args.to_string(),
                },
                args,
                CancellationToken::new(),
            )
            .await
    }
    let (first, second) = tokio::join!(
        invoke(client.clone(), "a", "first"),
        invoke(client.clone(), "b", "second")
    );
    assert_eq!(first.unwrap()["content"][0]["text"], "first");
    assert_eq!(second.unwrap()["content"][0]["text"], "second");
}

#[tokio::test]
async fn close_reaps_stdio_child_and_closes_http_session_idempotently() {
    let stdio = client("stdio", 2000);
    stdio.list().await.unwrap();
    let result = call(&stdio, "pid", CancellationToken::new()).await.unwrap();
    let pid = result["content"][0]["text"].as_str().unwrap().to_owned();
    assert!(std::path::Path::new(&format!("/proc/{pid}")).exists());
    stdio.close().await;
    assert!(
        !std::path::Path::new(&format!("/proc/{pid}")).exists(),
        "MCP stdio child PID {pid} was not reaped by close()"
    );
    stdio.close().await;

    let mut server = Command::new("python3")
        .args([FIXTURE, "http"])
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut url = String::new();
    BufReader::new(server.stdout.take().unwrap())
        .read_line(&mut url)
        .await
        .unwrap();
    let events_url = url.trim().trim_end_matches("/mcp").to_owned() + "/events";
    let http = client(&events_url, 2000);
    http.list().await.unwrap();
    http.close().await;
    http.close().await;
    server.kill().await.unwrap();
}
