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
    ] {
        let result = client(mode, 1000).list().await;
        assert!(result.is_err(), "{mode}");
        if mode == "collision" {
            assert!(matches!(result, Err(ToolError::InvalidRegistration(_))))
        }
    }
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
