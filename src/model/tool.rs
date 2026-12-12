//! Provider-neutral vocabulary for tool calling.
//!
//! # The concept
//!
//! A model can only produce text, so it cannot act on the world by itself.
//! *Tool calling* closes that gap in two steps:
//!
//! 1. We describe the tools we offer ([`ToolDefinition`]): a name, a
//!    description the model reads to decide when to use it, and a
//!    [JSON Schema] for its parameters.
//! 2. Instead of answering, the model may reply with one or more
//!    [`ToolCall`]s: "run this tool with these arguments".
//!
//! The model never runs anything. It only *asks*; running the tool and
//! sending the result back (as a [`Message::Tool`](super::Message::Tool)) is the
//! caller's job. Whether to send the result back at all is also the caller's
//! choice: using a tool call as a way to get structured output stops at step 2.
//!
//! [JSON Schema]: https://json-schema.org/

use serde_json::Value;

use super::ToolArguments;

/// A tool offered to the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolDefinition {
    /// The name the model uses to call the tool.
    pub name: String,
    /// What the tool does and when to use it. The model reads this to decide.
    pub description: String,
    /// JSON Schema of the tool's arguments, which must be an object schema.
    pub parameters: Value,
}

/// A request from the model to run one tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// Identifies this call so its result can be matched to it. A conversation
    /// may contain several calls to the same tool at once.
    pub id: String,
    /// Name of the tool to run.
    pub name: String,
    /// The arguments the model wrote, already parsed.
    pub arguments: ToolArguments,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_call_carries_parsed_arguments() {
        let call = ToolCall {
            id: "call_1".to_owned(),
            name: "get_weather".to_owned(),
            arguments: ToolArguments::parse(r#"{"city": "Paris"}"#),
        };
        assert!(matches!(call.arguments, ToolArguments::Valid(_)));
    }
}
