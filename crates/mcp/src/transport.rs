use super::{Failure, LIMIT, McpServer, Rpc};
use futures::TryStreamExt;
use reqwest::{
    Client, RequestBuilder, Response,
    header::{ACCEPT, CONTENT_TYPE, HeaderValue},
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    process::Stdio,
    sync::{
        Arc, Mutex as StdMutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, Command},
    sync::{Mutex, oneshot},
    task::JoinHandle,
};
use tokio_util::io::StreamReader;

type Dirty = Arc<AtomicBool>;
type Writer = Arc<Mutex<ChildStdin>>;
type Pending = Arc<StdMutex<HashMap<u64, oneshot::Sender<Rpc<Value>>>>>;

pub(super) enum Transport {
    Pipe {
        _child: ChildGuard,
        input: Writer,
        pending: Pending,
        alive: Arc<AtomicBool>,
        _reader: Background,
    },
    Http {
        endpoint: Endpoint,
        dirty: Dirty,
        listener: Option<Background>,
    },
}

// PyO3 may release the runtime on a thread outside Tokio. Always reap
// explicitly when possible, with kill_on_drop as a shutdown fallback.
pub(super) struct ChildGuard(Option<Child>, tokio::runtime::Handle);
impl ChildGuard {
    async fn kill_and_wait(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.start_kill();
            let _ = child.wait().await;
        }
    }
}
impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.start_kill();
            self.1.spawn(async move {
                let _ = child.wait().await;
            });
        }
    }
}

pub(super) struct Background(JoinHandle<()>);
impl Drop for Background {
    fn drop(&mut self) {
        self.0.abort()
    }
}

impl Transport {
    pub fn open(config: &McpServer, dirty: Dirty) -> Rpc<Self> {
        if let Some(command) = &config.command {
            let mut child = Command::new(command)
                .args(&config.args)
                .env_clear()
                .env("PATH", "/usr/local/bin:/usr/bin:/bin")
                .envs(&config.env)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()
                .map_err(|_| Failure::Transport)?;
            let input = Arc::new(Mutex::new(child.stdin.take().ok_or(Failure::Transport)?));
            let writer = input.clone();
            let mut output = BufReader::new(child.stdout.take().ok_or(Failure::Transport)?);
            let pending: Pending = Arc::new(StdMutex::new(HashMap::new()));
            let reader_pending = pending.clone();
            let alive = Arc::new(AtomicBool::new(true));
            let reader_alive = alive.clone();
            let reader = tokio::spawn(async move {
                // Read even while idle so list_changed invalidates the next snapshot.
                while let Ok(bytes) = line(&mut output, LIMIT).await {
                    let Ok(frame) = serde_json::from_slice::<Value>(&bytes) else {
                        break;
                    };
                    match incoming(&frame, &dirty) {
                        Ok(Incoming::Notify) => {}
                        Ok(Incoming::Reply(reply)) => {
                            if write(&writer, &reply).await.is_err() {
                                break;
                            }
                        }
                        Ok(Incoming::Response) => {
                            let routed = frame.get("id").and_then(Value::as_u64).and_then(|id| {
                                reader_pending.lock().unwrap().remove(&id).map(|sender| {
                                    let _ = sender.send(Ok(frame.clone()));
                                })
                            });
                            if routed.is_none() {
                                // An unmatched or malformed response invalidates the session.
                                for (_, sender) in reader_pending.lock().unwrap().drain() {
                                    let _ = sender.send(Err(Failure::Protocol));
                                }
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                reader_alive.store(false, Ordering::Release);
                for (_, sender) in reader_pending.lock().unwrap().drain() {
                    let _ = sender.send(Err(Failure::Transport));
                }
            });
            Ok(Self::Pipe {
                _child: ChildGuard(Some(child), tokio::runtime::Handle::current()),
                input,
                pending,
                alive,
                _reader: Background(reader),
            })
        } else {
            let endpoint = Endpoint {
                client: Client::builder()
                    .redirect(reqwest::redirect::Policy::none())
                    .build()
                    .map_err(|_| Failure::Transport)?,
                url: config.url.clone().ok_or(Failure::Protocol)?,
                session: Arc::new(StdMutex::new(None)),
                version: Arc::new(StdMutex::new(None)),
            };
            Ok(Self::Http {
                endpoint,
                dirty,
                listener: None,
            })
        }
    }

    pub fn live(&self) -> bool {
        match self {
            Self::Pipe { alive, .. } => alive.load(Ordering::Acquire),
            Self::Http { .. } => true,
        }
    }

    pub async fn close(&mut self) {
        match self {
            Self::Pipe {
                _child,
                pending,
                alive,
                _reader,
                ..
            } => {
                alive.store(false, Ordering::Release);
                _reader.0.abort();
                for (_, sender) in pending.lock().unwrap().drain() {
                    let _ = sender.send(Err(Failure::Transport));
                }
                _child.kill_and_wait().await;
            }
            Self::Http { listener, .. } => {
                if let Some(mut background) = listener.take() {
                    background.0.abort();
                    let _ = (&mut background.0).await;
                }
            }
        }
    }

    pub async fn initialized(&mut self, version: &str, changed: bool) -> Rpc<()> {
        let frame = json!({"jsonrpc":"2.0","method":"notifications/initialized"});
        match self {
            Self::Pipe { input, .. } => write(input, &frame).await,
            Self::Http {
                endpoint,
                dirty,
                listener,
            } => {
                *endpoint.version.lock().unwrap() = Some(version.to_string());
                endpoint.post(&frame).await?;
                if changed {
                    let ep = endpoint.clone();
                    let dirty = dirty.clone();
                    *listener = Some(Background(tokio::spawn(async move {
                        // A GET stream is optional. Reopen interrupted streams and
                        // re-list to cover notifications lost during the gap.
                        loop {
                            let response = ep
                                .headers(ep.client.get(&ep.url))
                                .header(ACCEPT, "text/event-stream")
                                .send()
                                .await;
                            match response {
                                Ok(r) if r.status() == 405 => break,
                                Ok(r)
                                    if r.status().is_success()
                                        && media(&r) == "text/event-stream" =>
                                {
                                    let _ = events(r, &ep, &dirty, false).await;
                                }
                                Ok(r) if r.status().is_client_error() => {
                                    dirty.store(true, Ordering::Release);
                                    break;
                                }
                                _ => {}
                            }
                            dirty.store(true, Ordering::Release);
                            tokio::time::sleep(Duration::from_secs(2)).await;
                        }
                    })));
                }
                Ok(())
            }
        }
    }

    pub async fn exchange(&self, frame: Value) -> Rpc<Value> {
        match self {
            Self::Pipe { input, pending, .. } => {
                let id = frame
                    .get("id")
                    .and_then(Value::as_u64)
                    .ok_or(Failure::Protocol)?;
                let (sender, receiver) = oneshot::channel();
                pending.lock().unwrap().insert(id, sender);
                let guard = PendingGuard {
                    pending: pending.clone(),
                    id,
                };
                let result = async {
                    write(input, &frame).await?;
                    receiver.await.map_err(|_| Failure::Transport)?
                }
                .await;
                drop(guard);
                result
            }
            Self::Http {
                endpoint, dirty, ..
            } => {
                let initialized = endpoint.version.lock().unwrap().is_some();
                let mut cancel =
                    CancelHttp(initialized.then(|| (endpoint.clone(), frame["id"].clone())));
                let result = endpoint.request(&frame, dirty).await;
                cancel.0 = None;
                result
            }
        }
    }
}

struct PendingGuard {
    pending: Pending,
    id: u64,
}
impl Drop for PendingGuard {
    fn drop(&mut self) {
        self.pending.lock().unwrap().remove(&self.id);
    }
}

async fn write(writer: &Writer, frame: &Value) -> Rpc<()> {
    let mut data = frame.to_string().into_bytes();
    if data.len() > LIMIT {
        return Err(Failure::Protocol);
    }
    data.push(b'\n');
    writer
        .lock()
        .await
        .write_all(&data)
        .await
        .map_err(|_| Failure::Transport)
}

async fn line(reader: &mut (impl AsyncBufRead + Unpin), limit: usize) -> Rpc<Vec<u8>> {
    let mut data = Vec::new();
    reader
        .take(limit as u64 + 1)
        .read_until(b'\n', &mut data)
        .await
        .map_err(|_| Failure::Transport)?;
    if data.is_empty() {
        return Err(Failure::Transport);
    }
    if data.pop() != Some(b'\n') {
        return Err(Failure::Protocol);
    }
    if data.last() == Some(&b'\r') {
        data.pop();
    }
    Ok(data)
}

enum Incoming {
    Response,
    Notify,
    Reply(Value),
}
fn incoming(frame: &Value, dirty: &Dirty) -> Rpc<Incoming> {
    if frame["jsonrpc"] != "2.0" {
        return Err(Failure::Protocol);
    }
    let Some(method) = frame.get("method") else {
        return Ok(Incoming::Response);
    };
    let method = method.as_str().ok_or(Failure::Protocol)?;
    if frame.get("error").is_some() || frame.get("result").is_some() {
        return Err(Failure::Protocol);
    }
    if let Some(id) = frame.get("id") {
        if !id.is_string() && !id.is_i64() {
            return Err(Failure::Protocol);
        }
        return Ok(Incoming::Reply(if method == "ping" {
            json!({"jsonrpc":"2.0","id":id,"result":{}})
        } else {
            json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"Method not found"}})
        }));
    }
    if method == "notifications/tools/list_changed" {
        dirty.store(true, Ordering::Release)
    }
    Ok(Incoming::Notify)
}

#[derive(Clone)]
pub(super) struct Endpoint {
    client: Client,
    url: String,
    version: Arc<StdMutex<Option<String>>>,
    session: Arc<StdMutex<Option<HeaderValue>>>,
}
impl Endpoint {
    fn headers(&self, mut request: RequestBuilder) -> RequestBuilder {
        if let Some(version) = self.version.lock().unwrap().as_deref() {
            request = request.header("MCP-Protocol-Version", version)
        }
        if let Some(id) = self.session.lock().unwrap().as_ref() {
            request = request.header("Mcp-Session-Id", id)
        }
        request
    }
    async fn post(&self, frame: &Value) -> Rpc<Response> {
        let body = frame.to_string();
        if body.len() > LIMIT {
            return Err(Failure::Protocol);
        }
        let response = self
            .headers(self.client.post(&self.url))
            .header(ACCEPT, "application/json, text/event-stream")
            .header(CONTENT_TYPE, "application/json")
            .body(body)
            .send()
            .await
            .map_err(|_| Failure::Transport)?;
        match response.status().as_u16() {
            200..=299 => Ok(response),
            404 if self.session.lock().unwrap().is_some() => Err(Failure::Expired),
            _ => Err(Failure::Transport),
        }
    }
    async fn request(&self, frame: &Value, dirty: &Dirty) -> Rpc<Value> {
        let mut response = self.post(frame).await?;
        if self.version.lock().unwrap().is_none()
            && let Some(id) = response.headers().get("Mcp-Session-Id")
        {
            if id.is_empty() || !id.as_bytes().iter().all(u8::is_ascii_graphic) {
                return Err(Failure::Protocol);
            }
            *self.session.lock().unwrap() = Some(id.clone());
        }
        match media(&response) {
            "text/event-stream" => events(response, self, dirty, true).await,
            "application/json" => {
                let mut bytes = vec![];
                while let Some(chunk) = response.chunk().await.map_err(|_| Failure::Transport)? {
                    if bytes.len() + chunk.len() > LIMIT {
                        return Err(Failure::Protocol);
                    }
                    bytes.extend_from_slice(&chunk);
                }
                serde_json::from_slice(&bytes).map_err(|_| Failure::Protocol)
            }
            _ => Err(Failure::Protocol),
        }
    }
}

fn media(response: &Response) -> &str {
    response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(';').next())
        .unwrap_or_default()
        .trim()
}

// Disconnecting a POST is not a cancellation signal in Streamable HTTP.
struct CancelHttp(Option<(Endpoint, Value)>);
impl Drop for CancelHttp {
    fn drop(&mut self) {
        if let Some((endpoint, id)) = self.0.take()
            && let Ok(handle) = tokio::runtime::Handle::try_current()
        {
            handle.spawn(async move {
                let frame = json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": {"requestId": id}
                });
                let _ = tokio::time::timeout(Duration::from_secs(2), endpoint.post(&frame)).await;
            });
        }
    }
}

async fn events(
    response: Response,
    endpoint: &Endpoint,
    dirty: &Dirty,
    expect_response: bool,
) -> Rpc<Value> {
    let mut reader = StreamReader::new(response.bytes_stream().map_err(std::io::Error::other));
    let mut data = vec![];
    loop {
        let bytes = line(&mut reader, LIMIT - data.len()).await?;
        if let Some(payload) = bytes.strip_prefix(b"data:") {
            data.extend_from_slice(payload.strip_prefix(b" ").unwrap_or(payload));
            data.push(b'\n');
        } else if bytes.is_empty() && !data.is_empty() {
            if data.iter().all(u8::is_ascii_whitespace) {
                data.clear();
                continue;
            }
            let frame = serde_json::from_slice(&data).map_err(|_| Failure::Protocol)?;
            data.clear();
            match incoming(&frame, dirty)? {
                Incoming::Reply(reply) => {
                    endpoint.post(&reply).await?;
                }
                Incoming::Notify => {}
                Incoming::Response if expect_response => return Ok(frame),
                Incoming::Response => return Err(Failure::Protocol),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn bounded_lines_require_a_delimiter() {
        assert!(line(&mut &b"12345\n"[..], 4).await.is_err());
        assert!(line(&mut &b"1234"[..], 4).await.is_err());
        assert_eq!(line(&mut &b"1234\n"[..], 4).await.unwrap(), b"1234");
    }
    #[test]
    fn malformed_notifications_are_rejected() {
        for value in [
            json!(null),
            json!({}),
            json!({"jsonrpc":"2.0","method":42}),
            json!({"jsonrpc":"1.0","method":"ping"}),
        ] {
            assert!(incoming(&value, &Arc::default()).is_err())
        }
    }
}
