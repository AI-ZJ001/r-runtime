use async_trait::async_trait;
use r_runtime_model::{ToolCall, ToolDefinition};
use r_runtime_protocol::PythonToolSpec;
use r_runtime_tools::{
    SourceTool, ToolError, ToolExecutor, ToolRegistry, ToolScheduler, ToolSource,
};
use serde_json::{Value, json};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio_util::sync::CancellationToken;

struct NoopExecutor;

#[async_trait]
impl ToolExecutor for NoopExecutor {
    async fn execute(
        &self,
        _tool: PythonToolSpec,
        _call: ToolCall,
        _cancellation: CancellationToken,
    ) -> Result<Value, ToolError> {
        Err(ToolError::Execution {
            tool: "unused".into(),
            message: "unused".into(),
        })
    }
}

struct TestSource {
    source: &'static str,
    exposed: Arc<Mutex<String>>,
    original: &'static str,
    timeout_ms: u64,
    delay: Duration,
    list_error: Option<&'static str>,
    lists: AtomicUsize,
    calls: Mutex<Vec<String>>,
}

impl TestSource {
    fn new(source: &'static str, exposed: &str, original: &'static str) -> Self {
        Self {
            source,
            exposed: Arc::new(Mutex::new(exposed.to_owned())),
            original,
            timeout_ms: 1000,
            delay: Duration::ZERO,
            list_error: None,
            lists: AtomicUsize::new(0),
            calls: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl ToolSource for TestSource {
    async fn list(&self) -> Result<Vec<SourceTool>, ToolError> {
        self.lists.fetch_add(1, Ordering::SeqCst);
        if let Some(message) = self.list_error {
            return Err(ToolError::Execution {
                tool: self.source.into(),
                message: message.into(),
            });
        }
        let name = self.exposed.lock().unwrap().clone();
        Ok(vec![SourceTool {
            definition: ToolDefinition {
                name,
                description: self.source.into(),
                parameters: json!({"type": "object"}),
            },
            original_name: self.original.into(),
            timeout_ms: self.timeout_ms,
            parallel_safe: true,
        }])
    }

    async fn call(
        &self,
        original: &str,
        call: ToolCall,
        _arguments: Value,
        _cancellation: CancellationToken,
    ) -> Result<Value, ToolError> {
        self.calls
            .lock()
            .unwrap()
            .push(format!("{}:{}:{}", self.source, original, call.id));
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        Ok(json!(format!("{}:{}", self.source, original)))
    }
}

fn scheduler() -> ToolScheduler {
    ToolScheduler::new(
        ToolRegistry::new(vec![]).unwrap(),
        Arc::new(NoopExecutor),
        2,
    )
    .unwrap()
}

fn call(id: &str, name: &str) -> ToolCall {
    ToolCall {
        id: id.into(),
        name: name.into(),
        arguments: "{}".into(),
    }
}

#[tokio::test]
async fn multi_source_catalog_routes_frozen_snapshots_and_rejects_conflicts() {
    let mut scheduler = scheduler();
    let first = Arc::new(TestSource::new("first", "z_tool", "shared"));
    let second = Arc::new(TestSource::new("second", "a_tool", "shared"));
    scheduler.add_source(first.clone());
    scheduler.add_source(second.clone());

    let catalog = scheduler.snapshot().await.unwrap();
    let names: Vec<_> = catalog
        .model_definitions()
        .into_iter()
        .map(|tool| tool.name)
        .collect();
    assert_eq!(names, ["a_tool", "z_tool"]);
    assert_eq!(first.lists.load(Ordering::SeqCst), 1);
    assert_eq!(second.lists.load(Ordering::SeqCst), 1);

    let results = scheduler
        .execute_snapshot(
            &catalog,
            vec![call("1", "z_tool"), call("2", "a_tool")],
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(results[0].1.as_ref().unwrap(), "first:shared");
    assert_eq!(results[1].1.as_ref().unwrap(), "second:shared");

    *first.exposed.lock().unwrap() = "changed".into();
    let stale = scheduler
        .execute_snapshot(
            &catalog,
            vec![call("3", "z_tool")],
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(stale[0].1.as_ref().unwrap(), "first:shared");

    let next = scheduler.snapshot().await.unwrap();
    let next_names: Vec<_> = next
        .model_definitions()
        .into_iter()
        .map(|tool| tool.name)
        .collect();
    assert_eq!(next_names, ["a_tool", "changed"]);
    let old_call = scheduler
        .execute_snapshot(&next, vec![call("4", "z_tool")], CancellationToken::new())
        .await
        .unwrap();
    assert!(matches!(old_call[0].1, Err(ToolError::UnknownTool(_))));

    let duplicate = Arc::new(TestSource::new("duplicate", "a_tool", "other"));
    scheduler.add_source(duplicate);
    assert!(matches!(
        scheduler.snapshot().await,
        Err(ToolError::InvalidRegistration(_))
    ));
    assert_eq!(
        first.calls.lock().unwrap().as_slice(),
        ["first:shared:1", "first:shared:3"]
    );
}

#[tokio::test]
async fn source_failures_and_timeouts_are_categorized() {
    let mut failing = scheduler();
    let mut bad = TestSource::new("bad", "bad_tool", "bad_tool");
    bad.list_error = Some("listing failed");
    failing.add_source(Arc::new(bad));
    let error = failing.snapshot().await.err().unwrap();
    assert!(matches!(error, ToolError::Execution { .. }));

    let mut slow = scheduler();
    let mut source = TestSource::new("slow", "slow_tool", "slow_tool");
    source.timeout_ms = 20;
    source.delay = Duration::from_millis(100);
    slow.add_source(Arc::new(source));
    let started = std::time::Instant::now();
    let results = slow
        .execute_batch(vec![call("1", "slow_tool")], CancellationToken::new())
        .await
        .unwrap();
    assert!(matches!(results[0].1, Err(ToolError::Timeout(_))));
    assert!(started.elapsed() < Duration::from_millis(500));
}
