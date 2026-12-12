//! Offers one tool (`add`) to a model and prints the tool calls it asks for.
//!
//! This shows the model layer only: the tool is *offered* in the request and
//! the model's *request to run it* is printed. Nothing is executed and no
//! result is sent back; that is the job of an agent loop.
//!
//! ```text
//! # Local Ollama (use a model with tool support, e.g. llama3.1 or qwen2.5)
//! BARELOOP_BASE_URL=http://localhost:11434/v1 BARELOOP_MODEL=llama3.1 \
//!     cargo run --example tools -- "Call add with a=1 and b=2"
//! ```

use std::process::ExitCode;

use bareloop::model::{
    CompletionRequest, Message, Model, ToolArguments, ToolDefinition,
    providers::openai_compatible::OpenAiCompatibleModel,
};
use serde_json::json;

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
        eprintln!("usage: cargo run --example tools -- <prompt>");
        return ExitCode::FAILURE;
    }

    let mut model = OpenAiCompatibleModel::new(base_url, model_name);
    if let Ok(api_key) = std::env::var("BARELOOP_API_KEY") {
        model = model.with_api_key(api_key);
    }

    let request = CompletionRequest {
        messages: vec![Message::user(prompt)],
        tools: vec![add_tool()],
        ..CompletionRequest::default()
    };

    let completion = match model.complete(&request).await {
        Ok(completion) => completion,
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::FAILURE;
        }
    };

    println!("finish reason: {:?}", completion.finish_reason);
    if !completion.message.text().is_empty() {
        println!("text: {}", completion.message.text());
    }
    if completion.message.tool_calls.is_empty() {
        println!("the model did not ask for any tool");
    }
    for call in &completion.message.tool_calls {
        println!("tool call {} -> {}", call.id, call.name);
        match &call.arguments {
            ToolArguments::Valid(arguments) => println!("  arguments: {arguments:?}"),
            ToolArguments::Invalid { raw, error } => {
                println!("  invalid arguments ({error}): {raw}");
            }
        }
    }
    ExitCode::SUCCESS
}

fn add_tool() -> ToolDefinition {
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
