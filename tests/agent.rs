//! Live integration tests for the `agent` layer.
//!
//! Run with:
//! ```text
//! cargo test --test agent -- --ignored
//! cargo test --test agent -- --ignored --nocapture
//! ```

mod common;

use std::time::{SystemTime, UNIX_EPOCH};

use bareloop::agent::{Agent, AgentConfig};
use bareloop::model::{Message, ToolDefinition};
use bareloop::tool::{Tool, ToolError, ToolFuture, ToolRegistry, parse_arguments};
use serde::Deserialize;
use serde_json::{Map, Value, json};

struct Add;

#[derive(Deserialize)]
struct AddInput {
    a: i64,
    b: i64,
}

impl Tool for Add {
    fn definition(&self) -> ToolDefinition {
        common::add_tool_definition()
    }

    fn call(&self, arguments: Map<String, Value>) -> ToolFuture<'_> {
        Box::pin(async move {
            let AddInput { a, b } = parse_arguments(arguments)?;
            a.checked_add(b)
                .map(|sum| sum.to_string())
                .ok_or_else(|| ToolError::new("the sum does not fit in 64 bits"))
        })
    }
}

struct UnixTime;

impl Tool for UnixTime {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "unix_time".to_owned(),
            description: "Returns the current time as seconds since the Unix epoch".to_owned(),
            parameters: json!({"type": "object", "properties": {}}),
        }
    }

    fn call(&self, _arguments: Map<String, Value>) -> ToolFuture<'_> {
        Box::pin(async {
            let elapsed = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|_| ToolError::new("the system clock is before the Unix epoch"))?;
            Ok(elapsed.as_secs().to_string())
        })
    }
}

#[tokio::test]
#[ignore = "requires a live OpenAI-compatible server configured via .env"]
async fn agent_remembers_previous_turn() {
    let model = common::model_from_env();
    let mut agent = Agent::new(
        model,
        AgentConfig {
            system_prompt: Some("You are a concise assistant.".to_owned()),
            ..AgentConfig::default()
        },
    );

    agent
        .run("Remember this secret code word: pineapple.")
        .await
        .expect("first turn succeeds");
    let reply = agent
        .run("What is the secret code word I asked you to remember?")
        .await
        .expect("second turn succeeds");

    println!("reply: {}", reply.message.text());
    assert_eq!(agent.history().len(), 4);
    assert!(reply.message.text().to_lowercase().contains("pineapple"));
}

#[tokio::test]
#[ignore = "requires a live OpenAI-compatible server configured via .env"]
async fn agent_runs_tools_and_answers() {
    let model = common::model_from_env();
    let mut tools = ToolRegistry::new();
    tools.register(Add).expect("register add");
    tools.register(UnixTime).expect("register unix_time");

    let mut agent = Agent::new(model, AgentConfig::default()).with_tools(tools);
    let reply = agent
        .run("Use the add tool to compute 1234 + 8765, and use the unix_time tool to get the current Unix timestamp.")
        .await
        .expect("agent run succeeds");

    let tool_results: Vec<&str> = agent
        .history()
        .iter()
        .filter_map(|message| match message {
            Message::Tool { content, .. } => Some(content.as_str()),
            _ => None,
        })
        .collect();

    println!("tool results: {tool_results:?}");
    println!("reply: {}", reply.message.text());
    assert!(tool_results.contains(&"9999"));
    assert!(tool_results.len() >= 2);
    assert!(!reply.message.text().trim().is_empty());
}
