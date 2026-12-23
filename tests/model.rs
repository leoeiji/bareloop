//! Live integration tests for the `model` layer.
//!
//! Run with:
//! ```text
//! cargo test --test model -- --ignored
//! cargo test --test model -- --ignored --nocapture
//! ```

mod common;

use bareloop::model::{
    CompletionRequest, FinishReason, Message, Model, StreamEvent, ToolArguments,
};
use serde_json::Value;

#[tokio::test]
#[ignore = "requires a live OpenAI-compatible server configured via .env"]
async fn complete_returns_non_empty_text() {
    let model = common::model_from_env();
    let request = CompletionRequest::new(vec![Message::user("Reply with one word: ok")]);

    let completion = model.complete(&request).await.expect("completion succeeds");
    println!("reply: {}", completion.message.text());
    assert!(!completion.message.text().trim().is_empty());
}

#[tokio::test]
#[ignore = "requires a live OpenAI-compatible server configured via .env"]
async fn stream_emits_deltas_matching_completion() {
    let model = common::model_from_env();
    let request = CompletionRequest::new(vec![Message::user(
        "Count from 1 to 5 separated by spaces.",
    )]);

    let mut streamed = String::new();
    let completion = model
        .complete_stream(&request, |event| {
            let StreamEvent::TextDelta(text) = event;
            streamed.push_str(&text);
        })
        .await
        .expect("stream completion succeeds");

    println!("streamed: {streamed}");
    assert!(!streamed.is_empty());
    assert_eq!(streamed, completion.message.text());
}

#[tokio::test]
#[ignore = "requires a live OpenAI-compatible server configured via .env"]
async fn model_requests_tool_call() {
    let model = common::model_from_env();
    let request = CompletionRequest {
        messages: vec![Message::user("Call the add tool with a=1 and b=2.")],
        tools: vec![common::add_tool_definition()],
        ..CompletionRequest::default()
    };

    let completion = model.complete(&request).await.expect("completion succeeds");
    assert_eq!(completion.finish_reason, FinishReason::ToolCalls);
    let call = completion
        .message
        .tool_calls
        .iter()
        .find(|call| call.name == "add")
        .expect("model calls add tool");
    match &call.arguments {
        ToolArguments::Valid(arguments) => {
            assert_eq!(arguments.get("a").and_then(Value::as_i64), Some(1));
            assert_eq!(arguments.get("b").and_then(Value::as_i64), Some(2));
        }
        ToolArguments::Invalid { raw, error } => {
            panic!("expected valid tool arguments, got error ({error}): {raw}");
        }
    }
}
