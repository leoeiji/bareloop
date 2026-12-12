//! An agent that uses tools: it asks the model, runs the tools the model
//! requests, and prints every step of the loop.
//!
//! Two tools are offered, `add` and `unix_time`. A prompt that needs both
//! shows the loop doing more than one model call:
//!
//! ```text
//! # Local Ollama (use a model with tool support, e.g. llama3.1 or qwen2.5)
//! BARELOOP_BASE_URL=http://localhost:11434/v1 BARELOOP_MODEL=llama3.1 \
//!     cargo run --example agent_tools -- \
//!     "What is 1234 + 8765, and how many seconds since the Unix epoch is it now?"
//! ```

use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use bareloop::agent::{Agent, AgentConfig};
use bareloop::model::{Message, ToolDefinition, providers::OpenAiCompatibleModel};
use bareloop::tool::{Tool, ToolError, ToolFuture, ToolRegistry, parse_arguments};
use serde::Deserialize;
use serde_json::{Map, Value, json};

/// Adds two integers.
struct Add;

#[derive(Deserialize)]
struct AddInput {
    a: i64,
    b: i64,
}

impl Tool for Add {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "add".to_owned(),
            description: "Adds two integers and returns the sum".to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            }),
        }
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

/// Reports the current time. A model cannot know it, which makes this a good
/// example of what a tool is for.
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

#[tokio::main]
async fn main() -> ExitCode {
    let (Ok(base_url), Ok(model_name)) = (
        std::env::var("BARELOOP_BASE_URL"),
        std::env::var("BARELOOP_MODEL"),
    ) else {
        eprintln!("error: BARELOOP_BASE_URL and BARELOOP_MODEL must be set");
        return ExitCode::FAILURE;
    };
    let prompt = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    if prompt.is_empty() {
        eprintln!("usage: cargo run --example agent_tools -- <prompt>");
        return ExitCode::FAILURE;
    }

    let mut model = OpenAiCompatibleModel::new(base_url, model_name);
    if let Ok(api_key) = std::env::var("BARELOOP_API_KEY") {
        model = model.with_api_key(api_key);
    }

    let mut tools = ToolRegistry::new();
    for registered in [tools.register(Add), tools.register(UnixTime)] {
        if let Err(error) = registered {
            eprintln!("error: {error}");
            return ExitCode::FAILURE;
        }
    }
    let mut agent = Agent::new(model, AgentConfig::default()).with_tools(tools);

    let reply = match agent.run(prompt).await {
        Ok(reply) => reply,
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::FAILURE;
        }
    };

    // The history is the whole story of the run: what the model asked for and
    // what each tool answered.
    for message in agent.history() {
        match message {
            Message::Assistant(assistant) => {
                for call in &assistant.tool_calls {
                    println!(
                        "model asks: {}({})",
                        call.name,
                        call.arguments.to_json_string()
                    );
                }
            }
            Message::Tool { content, .. } => println!("tool says:  {content}"),
            Message::System { .. } | Message::User { .. } => {}
        }
    }
    println!("\n{}", reply.message.text());
    ExitCode::SUCCESS
}
