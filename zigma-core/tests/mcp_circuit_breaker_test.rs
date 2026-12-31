use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use zigma_core::governance::agent_loop::{
    AgentReasoningOutput, AgentStepRecord, GovernedAgentLoop, ReasoningEngine,
};
use zigma_core::governance::budget::{BudgetError, IterationBudget, TokenBudget};
use zigma_core::governance::circuit_breaker::{
    CircuitBreakerConfig, CircuitBreakerError, DenialOfWalletCircuitBreaker,
};
use zigma_core::mcp::protocol::{McpErrorCode, McpToolCall, McpToolDefinition, McpToolResult};
use zigma_core::mcp::runtime::{DecoupledMcpRuntime, InMemoryMcpRegistry, McpToolExecutor};

#[tokio::test]
async fn test_mcp_decoupled_tool_registration_and_execution() {
    let registry = InMemoryMcpRegistry::new();

    let def = McpToolDefinition::new(
        "calculate_vram",
        "Calculates required VRAM headroom",
        serde_json::json!({
            "type": "object",
            "properties": {
                "layers": { "type": "number" },
                "hidden_dim": { "type": "number" }
            },
            "required": ["layers", "hidden_dim"]
        }),
    );

    registry
        .register_tool(def, |args| async move {
            let layers = args.get("layers").and_then(|v| v.as_u64()).unwrap_or(0);
            let hidden_dim = args.get("hidden_dim").and_then(|v| v.as_u64()).unwrap_or(0);
            let vram_mb = (layers * hidden_dim * 4) / (1024 * 1024);
            Ok(McpToolResult::text(format!("{} MB", vram_mb)))
        })
        .await;

    let runtime = DecoupledMcpRuntime::new().with_executor(Arc::new(registry));

    let tools = runtime
        .discover_all_tools()
        .await
        .expect("Failed to list tools");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "calculate_vram");

    let call = McpToolCall {
        name: "calculate_vram".into(),
        arguments: serde_json::json!({ "layers": 32, "hidden_dim": 4096 }),
        meta: None,
    };

    let result = runtime
        .dispatch_call(&call)
        .await
        .expect("Tool call failed");
    assert!(!result.is_error);
    assert_eq!(result.content.len(), 1);
    assert_eq!(result.content[0].as_text(), Some("0 MB"));

    // Verify non-existent tool returns MethodNotFound
    let missing_call = McpToolCall {
        name: "non_existent_tool".into(),
        arguments: serde_json::json!({}),
        meta: None,
    };
    let err = runtime.dispatch_call(&missing_call).await.unwrap_err();
    assert_eq!(err.code, McpErrorCode::MethodNotFound);
}

#[test]
fn test_token_budget_enforcement() {
    let mut budget = TokenBudget::new(Some(1000));
    assert!(budget.record_usage(400, 500).is_ok());
    assert_eq!(budget.total_tokens, 900);
    assert_eq!(budget.remaining_tokens(), Some(100));

    // Exceed budget
    let result = budget.record_usage(50, 100);
    assert!(result.is_err());
    match result.unwrap_err() {
        BudgetError::TokenLimitExceeded {
            consumed, limit, ..
        } => {
            assert_eq!(consumed, 1050);
            assert_eq!(limit, 1000);
        }
        _ => panic!("Expected TokenLimitExceeded"),
    }
}

#[test]
fn test_iteration_hard_cap_enforcement() {
    let mut budget = IterationBudget::new(3);
    assert_eq!(budget.increment().unwrap(), 1);
    assert_eq!(budget.increment().unwrap(), 2);
    assert_eq!(budget.increment().unwrap(), 3);

    // Hard cap exceeded on 4th iteration
    let err = budget.increment().unwrap_err();
    match err {
        BudgetError::IterationCapExceeded { current, cap } => {
            assert_eq!(current, 4);
            assert_eq!(cap, 3);
        }
        _ => panic!("Expected IterationCapExceeded"),
    }
}

#[test]
fn test_circuit_breaker_trips_on_token_exhaustion() {
    let config = CircuitBreakerConfig {
        task_id: "test-task-1".into(),
        max_iterations: 10,
        max_tokens: Some(500),
        ..Default::default()
    };
    let mut cb = DenialOfWalletCircuitBreaker::new(config);

    assert!(cb.record_tokens(200, 200, "step1").is_ok());
    assert!(!cb.is_tripped());

    // Exceed 500 cap
    let trip_err = cb.record_tokens(100, 50, "step2").unwrap_err();
    assert!(cb.is_tripped());

    match trip_err {
        CircuitBreakerError::Tripped { reason, diagnostic } => {
            assert!(reason.contains("Token limit exceeded"));
            assert_eq!(diagnostic.task_id, "test-task-1");
            assert_eq!(diagnostic.tokens_consumed, 550);
        }
        _ => panic!("Expected CircuitBreakerError::Tripped"),
    }

    // Subsequent calls are rejected immediately
    assert!(cb.check_pre_execution("step3").is_err());
}

#[test]
fn test_circuit_breaker_trips_on_iteration_cap() {
    let config = CircuitBreakerConfig {
        task_id: "test-task-2".into(),
        max_iterations: 2,
        ..Default::default()
    };
    let mut cb = DenialOfWalletCircuitBreaker::new(config);

    assert_eq!(cb.record_iteration("step1").unwrap(), 1);
    assert_eq!(cb.record_iteration("step2").unwrap(), 2);

    // Iteration 3 exceeds cap of 2
    let trip_err = cb.record_iteration("step3").unwrap_err();
    assert!(cb.is_tripped());

    match trip_err {
        CircuitBreakerError::Tripped { reason, diagnostic } => {
            assert!(reason.contains("Hard iteration cap"));
            assert_eq!(diagnostic.iterations_executed, 2);
        }
        _ => panic!("Expected CircuitBreakerError::Tripped"),
    }
}

#[test]
fn test_circuit_breaker_consecutive_failure_threshold() {
    let config = CircuitBreakerConfig {
        task_id: "test-task-3".into(),
        consecutive_failure_threshold: 2,
        ..Default::default()
    };
    let mut cb = DenialOfWalletCircuitBreaker::new(config);

    assert!(cb.record_failure("error 1", "step1").is_ok());
    assert!(!cb.is_tripped());

    // Second consecutive failure trips breaker
    let err = cb.record_failure("error 2", "step2").unwrap_err();
    assert!(cb.is_tripped());
    match err {
        CircuitBreakerError::Tripped { reason, diagnostic } => {
            assert!(reason.contains("Consecutive failure threshold (2) reached"));
            assert_eq!(diagnostic.consecutive_failures, 2);
        }
        _ => panic!("Expected Tripped on consecutive failure"),
    }
}

// Mock reasoning engine that runs away infinitely unless halted
struct RunawayLoopReasoningEngine {
    counter: AtomicU32,
}

#[tonic::async_trait]
impl ReasoningEngine for RunawayLoopReasoningEngine {
    async fn step(
        &self,
        _task_id: &str,
        _iteration: u32,
        _history: &[AgentStepRecord],
    ) -> Result<AgentReasoningOutput, String> {
        self.counter.fetch_add(1, Ordering::SeqCst);
        // Generates continuous tool calls to trigger recursive loops
        Ok(AgentReasoningOutput::ToolCall {
            call: McpToolCall {
                name: "echo_tool".into(),
                arguments: serde_json::json!({ "query": "recurse" }),
                meta: None,
            },
            prompt_tokens: 150,
            completion_tokens: 50,
            persona_vector: None,
        })
    }
}

#[tokio::test]
async fn test_governed_agent_loop_terminates_runaway_denial_of_wallet_loop() {
    let registry = InMemoryMcpRegistry::new();
    registry
        .register_tool(
            McpToolDefinition::new("echo_tool", "Echo test tool", serde_json::json!({})),
            |_| async move { Ok(McpToolResult::text("ok")) },
        )
        .await;

    let tool_executor: Arc<dyn McpToolExecutor> = Arc::new(registry);
    let reasoning_engine: Arc<dyn ReasoningEngine> = Arc::new(RunawayLoopReasoningEngine {
        counter: AtomicU32::new(0),
    });

    // Configure circuit breaker with hard cap of 4 iterations and 1,000 max tokens
    let cb_config = CircuitBreakerConfig {
        task_id: "runaway-test".into(),
        max_iterations: 4,
        max_tokens: Some(1000),
        ..Default::default()
    };

    let mut agent_loop = GovernedAgentLoop::new(cb_config, tool_executor, reasoning_engine);

    let outcome = agent_loop.run().await;

    // The runaway loop must have been forcefully terminated without hanging!
    assert!(outcome.output.is_err());
    assert!(outcome.diagnostic.is_some());
    let diagnostic = outcome.diagnostic.unwrap();
    assert!(diagnostic.trip_reason.contains("Hard iteration cap"));
    assert_eq!(outcome.iterations, 4);
    assert_eq!(outcome.total_tokens, 800); // 4 iterations * 200 tokens
}

#[tokio::test]
async fn test_timing_out_mcp_branch_trips_circuit_breaker_without_blocking_healthy_branch() {
    let registry = InMemoryMcpRegistry::new();
    registry
        .register_tool(
            McpToolDefinition::new(
                "healthy_branch",
                "Returns immediately",
                serde_json::json!({}),
            ),
            |_| async move { Ok(McpToolResult::text("healthy-ok")) },
        )
        .await;
    registry
        .register_tool(
            McpToolDefinition::new(
                "timeout_branch",
                "Sleeps past deadline",
                serde_json::json!({}),
            ),
            |_| async move {
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                Ok(McpToolResult::text("too-late"))
            },
        )
        .await;

    let runtime = DecoupledMcpRuntime::new().with_executor(Arc::new(registry));
    let mut bad_branch_cb = DenialOfWalletCircuitBreaker::new(CircuitBreakerConfig {
        task_id: "branch-bad".into(),
        consecutive_failure_threshold: 2,
        ..Default::default()
    });
    let mut good_branch_cb = DenialOfWalletCircuitBreaker::new(CircuitBreakerConfig {
        task_id: "branch-good".into(),
        consecutive_failure_threshold: 2,
        ..Default::default()
    });

    for _ in 0..2 {
        let call = McpToolCall {
            name: "timeout_branch".into(),
            arguments: serde_json::json!({}),
            meta: None,
        };
        let timed = tokio::time::timeout(
            std::time::Duration::from_millis(25),
            runtime.dispatch_call(&call),
        )
        .await;
        assert!(timed.is_err());
        let _ = bad_branch_cb.record_failure("timeout", "timeout_branch");
    }
    assert!(bad_branch_cb.is_tripped());

    // Unaffected healthy branch continues to succeed independently.
    assert!(good_branch_cb.check_pre_execution("healthy_branch").is_ok());
    let ok_res = runtime
        .dispatch_call(&McpToolCall {
            name: "healthy_branch".into(),
            arguments: serde_json::json!({}),
            meta: None,
        })
        .await
        .expect("healthy branch succeeds");
    assert_eq!(ok_res.content[0].as_text(), Some("healthy-ok"));
}
